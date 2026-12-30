"""Trajectory generation in joint space and Cartesian space.

Units: metres, radians and seconds.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

import config
import fk

# ASSUMED: the datasheet does not list per-joint acceleration limits
DEFAULT_QDD_MAX = 2.0      # rad/s^2
DEFAULT_A_LINEAR = 0.5     # m/s^2
DEFAULT_A_ANGULAR = 1.0    # rad/s^2


@dataclass(frozen=True)
class JointTrajectory:
    t: np.ndarray    # (N,)
    q: np.ndarray    # (N, 6)
    qd: np.ndarray   # (N, 6)
    qdd: np.ndarray  # (N, 6)


@dataclass(frozen=True)
class CartesianTrajectory:
    t: np.ndarray      # (N,)
    poses: np.ndarray  # (N, 4, 4)
    twist: np.ndarray  # (N, 6) [vx, vy, vz, wx, wy, wz] in the world frame


# Peak velocity and acceleration of each profile for distance 1 and duration 1
_PEAKS = {
    "quintic": (1.875, 10.0 / np.sqrt(3.0)),
    "trapezoidal": (1.5, 4.5),
}


def _time_scaling(duration, dt, method):
    """Return t, s, sd, sdd where s goes from 0 to 1."""
    steps = max(int(np.ceil(duration / dt)), 1)
    total = steps * dt
    t = np.linspace(0.0, total, steps + 1)
    tau = t / total

    if method == "quintic":
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        sd = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / total
        sdd = (60 * tau - 180 * tau**2 + 120 * tau**3) / total**2
    else:  # trapezoidal velocity with one third of the time per ramp
        ramp = 1.0 / 3.0
        peak, acc = 1.5, 4.5
        rising = tau < ramp
        falling = tau > 1 - ramp
        s = np.where(rising, 0.5 * acc * tau**2,
                     np.where(falling, 1 - 0.5 * acc * (1 - tau)**2,
                              peak * (tau - ramp / 2)))
        sd = np.where(rising, acc * tau,
                      np.where(falling, acc * (1 - tau), peak)) / total
        sdd = np.where(rising, acc,
                    np.where(falling, -acc, 0.0)) / total**2
    return t, s, sd, sdd


def _minimum_duration(distance, v_max, a_max, method):
    """Shortest duration that respects the velocity and acceleration limits."""
    peak_v, peak_a = _PEAKS[method]
    distance = np.abs(distance)
    return float(max(np.max(peak_v * distance / v_max),
                     np.max(np.sqrt(peak_a * distance / a_max))))


def _check_options(method, speed_scale, dt):
    if method not in _PEAKS:
        raise ValueError(f"method must be one of {sorted(_PEAKS)}")
    if not 0 < speed_scale <= 1:
        raise ValueError("speed_scale must be in (0, 1]")
    if dt <= 0:
        raise ValueError("dt must be positive")


def joint_trajectory(q_start, q_end, method="quintic", speed_scale=0.5,
                     qdd_max=DEFAULT_QDD_MAX, dt=config.CONTROL.dt):
    """Synchronised point-to-point motion: all joints start and stop together."""
    _check_options(method, speed_scale, dt)
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)
    for q in (q_start, q_end):
        if not fk.within_joint_limits(q):
            raise ValueError(f"joint limits exceeded: {q}")

    delta = q_end - q_start
    v_max = speed_scale * np.array(config.ROBOT.qd_max)
    duration = _minimum_duration(delta, v_max, qdd_max, method)
    t, s, sd, sdd = _time_scaling(duration, dt, method)

    return JointTrajectory(
        t=t,
        q=q_start + np.outer(s, delta),
        qd=np.outer(sd, delta),
        qdd=np.outer(sdd, delta),
    )


def waypoint_trajectory(waypoints, **options):
    """Join point-to-point motions, stopping at every waypoint."""
    if len(waypoints) < 2:
        raise ValueError("at least two waypoints are required")
    segments = [joint_trajectory(a, b, **options)
                for a, b in zip(waypoints[:-1], waypoints[1:])]

    times, offset = [segments[0].t], segments[0].t[-1]
    for segment in segments[1:]:
        times.append(segment.t[1:] + offset)
        offset += segment.t[-1]

    def stack(name):
        parts = [getattr(segments[0], name)]
        parts += [getattr(segment, name)[1:] for segment in segments[1:]]
        return np.vstack(parts)

    return JointTrajectory(np.concatenate(times), stack("q"),
                        stack("qd"), stack("qdd"))


def cartesian_trajectory(T_start, T_end, method="quintic", speed_scale=1.0,
                        dt=config.CONTROL.dt):
    """Straight-line position path with constant-axis rotation."""
    _check_options(method, speed_scale, dt)
    T_start = np.array(getattr(T_start, "A", T_start), dtype=float)
    T_end = np.array(getattr(T_end, "A", T_end), dtype=float)

    delta_p = T_end[:3, 3] - T_start[:3, 3]
    rotvec = Rotation.from_matrix(T_end[:3, :3] @ T_start[:3, :3].T).as_rotvec()

    duration = max(
        _minimum_duration(np.linalg.norm(delta_p),
                          speed_scale * config.CONTROL.v_max_linear,
                        DEFAULT_A_LINEAR, method),
        _minimum_duration(np.linalg.norm(rotvec),
                          speed_scale * config.CONTROL.v_max_angular,
                        DEFAULT_A_ANGULAR, method),
    )
    t, s, sd, _ = _time_scaling(duration, dt, method)

    poses = np.tile(np.eye(4), (len(t), 1, 1))
    rotations = Rotation.from_rotvec(np.outer(s, rotvec)).as_matrix()
    poses[:, :3, :3] = rotations @ T_start[:3, :3]
    poses[:, :3, 3] = T_start[:3, 3] + np.outer(s, delta_p)
    twist = np.outer(sd, np.concatenate([delta_p, rotvec]))
    return CartesianTrajectory(t, poses, twist)