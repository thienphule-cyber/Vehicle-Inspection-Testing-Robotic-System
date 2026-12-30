"""Resolved Motion Rate Control (RMRC).

A twist is [vx, vy, vz, wx, wy, wz] of the flange in m/s and rad/s.
singularity.py can replace the default solver through the `solver` argument.
"""

from dataclasses import dataclass

import numpy as np

import config
import fk
import ik


@dataclass(frozen=True)
class StepResult:
    q: np.ndarray    # joint angles after the step
    qd: np.ndarray   # joint velocities actually applied
    scale: float     # 1.0 means no joint limit slowed the motion


@dataclass(frozen=True)
class FollowResult:
    q: np.ndarray                  # (N, 6)
    qd: np.ndarray                 # (N, 6)
    position_error: np.ndarray     # (N,)
    orientation_error: np.ndarray  # (N,)


def damped_solve(J, twist, damping=0.01):
    """Joint velocities from J qd = twist, with light constant damping."""
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), twist)


def limit_twist(twist, v_max=config.CONTROL.v_max_linear,
                w_max=config.CONTROL.v_max_angular):
    """Limit linear and angular speed without changing their directions."""
    limited = np.array(twist, dtype=float)
    if limited.shape != (6,) or not np.all(np.isfinite(limited)):
        raise ValueError("twist must contain six finite values")
    for part, maximum in ((slice(0, 3), v_max), (slice(3, 6), w_max)):
        speed = np.linalg.norm(limited[part])
        if speed > maximum:
            limited[part] *= maximum / speed
    return limited


def rmrc_step(q, twist, dt=config.CONTROL.dt, base=None, frame="world",
            solver=damped_solve):
    """Move the flange with the requested twist for one time step."""
    if frame not in ("world", "tool"):
        raise ValueError("frame must be 'world' or 'tool'")
    if dt <= 0:
        raise ValueError("dt must be positive")

    q = np.array(q, dtype=float)
    twist = limit_twist(twist)
    if frame == "tool":
        R = fk.forward_kinematics(q, base)[:3, :3]
        twist = np.concatenate([R @ twist[:3], R @ twist[3:]])

    qd = np.asarray(solver(ik.jacobian(q, base), twist), dtype=float)

    # All joints are scaled together so the Cartesian direction is preserved
    r = config.ROBOT
    ratio = np.max(np.abs(qd) / np.array(r.qd_max))
    scale = 1.0 if ratio <= 1 else 1.0 / ratio

    step = qd * scale * dt
    for i in range(r.dof):
        if step[i] > 0 and q[i] + step[i] > r.q_max[i]:
            fraction = max(r.q_max[i] - q[i], 0.0) / step[i]
        elif step[i] < 0 and q[i] + step[i] < r.q_min[i]:
            fraction = min(r.q_min[i] - q[i], 0.0) / step[i]
        else:
            continue
        step *= fraction
        scale *= fraction

    return StepResult(q + step, step / dt, float(scale))


def follow_trajectory(q0, trajectory, gain=5.0, base=None,
                    solver=damped_solve):
    """Track a traj.CartesianTrajectory with feedforward and feedback."""
    n = len(trajectory.t)
    q = np.zeros((n, config.ROBOT.dof))
    qd = np.zeros_like(q)
    errors = np.zeros((n, 6))
    q[0] = q0
    errors[0] = ik.pose_error(fk.forward_kinematics(q[0], base),
                            trajectory.poses[0])

    for k in range(n - 1):
        dt = trajectory.t[k + 1] - trajectory.t[k]
        feedforward = 0.5 * (trajectory.twist[k] + trajectory.twist[k + 1])
        result = rmrc_step(q[k], feedforward + gain * errors[k], dt, base,
                        solver=solver)
        q[k + 1], qd[k] = result.q, result.qd
        errors[k + 1] = ik.pose_error(
            fk.forward_kinematics(q[k + 1], base), trajectory.poses[k + 1])

    return FollowResult(q, qd,
                        np.linalg.norm(errors[:, :3], axis=1),
                        np.linalg.norm(errors[:, 3:], axis=1))