"""Numerical inverse kinematics for the ABB IRB 2600.

Damped least squares (Levenberg-Marquardt) with joint limits and restarts.
All poses are 4x4 transforms in the world frame. Units: metres and radians.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

import config
import fk


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    success: bool
    position_error: float
    orientation_error: float
    iterations: int


def jacobian(q, base=None):
    """Return the 6x6 geometric Jacobian [v; w] in the world frame."""
    transforms = fk.link_transforms(q, base)
    p_end = transforms[-1][:3, 3]
    J = np.zeros((6, config.ROBOT.dof))
    for i, T in enumerate(transforms[:-1]):
        axis = T[:3, 2]
        J[:3, i] = np.cross(axis, p_end - T[:3, 3])
        J[3:, i] = axis
    return J


def pose_error(T_current, T_target):
    """Return [position error; rotation vector error] in the world frame."""
    error = np.zeros(6)
    error[:3] = T_target[:3, 3] - T_current[:3, 3]
    R_error = T_target[:3, :3] @ T_current[:3, :3].T
    error[3:] = Rotation.from_matrix(R_error).as_rotvec()
    return error


def _as_target(target):
    T = np.array(getattr(target, "A", target), dtype=float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("target must be a finite 4x4 homogeneous transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError("target rotation must be a valid rotation matrix")
    return T


def _closest_equivalent(q, reference):
    """Shift joints by full turns towards the reference, within limits."""
    result = q.copy()
    r = config.ROBOT
    for i in range(r.dof):
        candidates = q[i] + 2 * np.pi * np.arange(-2, 3)
        valid = candidates[(candidates >= r.q_min[i]) & (candidates <= r.q_max[i])]
        result[i] = valid[np.argmin(np.abs(valid - reference[i]))]
    return result


def inverse_kinematics(
    target,
    q0=None,
    base=None,
    position_tolerance=1e-4,
    orientation_tolerance=1e-3,
    max_iterations=200,
    restarts=30,
    max_step=0.3,
    seed=0,
):
    """Solve for the joint angles that place the flange at the target pose.

    The search starts at q0 (home pose by default) and then uses random
    restarts. If no solution is found, the best attempt is returned with
    success=False.
    """
    T_target = _as_target(target)
    r = config.ROBOT
    q_start = np.array(r.q_home if q0 is None else q0, dtype=float)
    q_start = np.clip(q_start, r.q_min, r.q_max)
    rng = np.random.default_rng(seed)

    best = None
    total_iterations = 0

    for attempt in range(restarts + 1):
        q = q_start.copy() if attempt == 0 else rng.uniform(r.q_min, r.q_max)

        for _ in range(max_iterations):
            error = pose_error(fk.forward_kinematics(q, base), T_target)
            position = np.linalg.norm(error[:3])
            orientation = np.linalg.norm(error[3:])
            if position < position_tolerance and orientation < orientation_tolerance:
                q = _closest_equivalent(q, q_start)
                return IKResult(q, True, position, orientation, total_iterations)

            J = jacobian(q, base)
            damping = 0.5 * error @ error + 1e-6
            dq = np.linalg.solve(J.T @ J + damping * np.eye(r.dof), J.T @ error)
            largest = np.max(np.abs(dq))
            if largest > max_step:
                dq *= max_step / largest
            q = np.clip(q + dq, r.q_min, r.q_max)
            total_iterations += 1

        error = pose_error(fk.forward_kinematics(q, base), T_target)
        score = np.linalg.norm(error)
        if best is None or score < best[0]:
            best = (score, q, error)

    _, q, error = best
    return IKResult(
        q,
        False,
        np.linalg.norm(error[:3]),
        np.linalg.norm(error[3:]),
        total_iterations,
    )


def inverse_kinematics_camera(target, q0=None, base=None, **options):
    """Solve for the joint angles that place the camera at the target pose."""
    T_flange_camera = np.array(config.CAMERA.T_flange_camera)
    T_flange = _as_target(target) @ np.linalg.inv(T_flange_camera)
    return inverse_kinematics(T_flange, q0=q0, base=base, **options)