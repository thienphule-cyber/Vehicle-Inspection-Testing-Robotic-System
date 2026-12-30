"""Position-Based Visual Servoing (PBVS) for the eye-in-hand RGB-D camera.

camera pose error -> camera twist -> flange twist -> RMRC with DLS
All poses are 4x4 transforms in the world frame.
"""

from dataclasses import dataclass

import numpy as np

import config
import fk
import ik
import singularity
import velocity


@dataclass(frozen=True)
class ServoResult:
    path: np.ndarray      # (N, 6) joint angles
    success: bool
    reason: str           # "converged", "lost_target", "unsafe" or "timeout"
    position_error: float
    orientation_error: float


def _as_matrix(T):
    return np.array(getattr(T, "A", T), dtype=float)


class PBVS:
    def __init__(self, base=None, gain=config.CONTROL.pbvs_gain,
                solver=singularity.dls_solve):
        if gain <= 0:
            raise ValueError("gain must be positive")
        self.base = base
        self.gain = gain
        self.solver = solver

    def errors(self, q, target):
        """Return (position error norm, orientation error norm)."""
        error = ik.pose_error(fk.camera_pose(q, self.base), _as_matrix(target))
        return (float(np.linalg.norm(error[:3])),
                float(np.linalg.norm(error[3:])))

    def reached(self, q, target):
        position, orientation = self.errors(q, target)
        return (position < config.CONTROL.position_tolerance
                and orientation < config.CONTROL.orientation_tolerance)

    def camera_twist(self, q, target):
        """Desired camera velocity, limited to the configured speeds."""
        error = ik.pose_error(fk.camera_pose(q, self.base), _as_matrix(target))
        return velocity.limit_twist(self.gain * error)

    def flange_twist(self, q, camera_twist):
        """Convert a camera-origin twist to a flange-origin twist."""
        offset = (fk.camera_pose(q, self.base)[:3, 3]
                - fk.forward_kinematics(q, self.base)[:3, 3])
        v, w = camera_twist[:3], camera_twist[3:]
        return np.concatenate([v - np.cross(w, offset), w])

    def step(self, q, target, dt=config.CONTROL.dt):
        twist = self.flange_twist(q, self.camera_twist(q, target))
        return velocity.rmrc_step(q, twist, dt, self.base, solver=self.solver)

    def servo(self, q0, target, dt=config.CONTROL.dt, timeout=30.0,
            is_safe=None, on_step=None):
        """Drive the camera to the target.

        target:  a 4x4 camera pose, or a function f(q) returning the latest
                pose estimate (None when the target is lost).
        is_safe: optional function f(q) -> bool, checked before every move.
        on_step: optional function f(q), for example to update the display.
        """
        if dt <= 0 or timeout <= 0:
            raise ValueError("dt and timeout must be positive")
        get_target = target if callable(target) else lambda q: target
        path = [np.array(q0, dtype=float)]
        goal = None

        def result(reason):
            position, orientation = (
                (np.inf, np.inf) if goal is None
                else self.errors(path[-1], goal))
            return ServoResult(np.array(path), reason == "converged", reason,
                            position, orientation)

        for _ in range(int(timeout / dt)):
            latest = get_target(path[-1])
            if latest is None:
                return result("lost_target")
            goal = _as_matrix(latest)
            if self.reached(path[-1], goal):
                return result("converged")
            q_next = self.step(path[-1], goal, dt).q
            if is_safe is not None and not is_safe(q_next):
                return result("unsafe")
            path.append(q_next)
            if on_step is not None:
                on_step(q_next)

        return result("timeout")