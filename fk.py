"""Forward kinematics of the ABB IRB 2600 using standard DH parameters.

All transforms are 4x4 numpy arrays. Units: metres and radians.
"""

import numpy as np

import config


def dh_transform(theta, d, a, alpha):
    """Return the transform of one standard DH link."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _as_joint_vector(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (config.ROBOT.dof,):
        raise ValueError(f"q must have shape ({config.ROBOT.dof},), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must contain only finite values")
    return q


def _as_matrix(base):
    """Accept None, a 4x4 array or a spatialmath SE3."""
    if base is None:
        return np.eye(4)
    matrix = np.array(getattr(base, "A", base), dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError("base must be a 4x4 homogeneous transform")
    return matrix


def link_transforms(q, base=None):
    """Return [base, frame 1, ..., frame 6] expressed in the world frame."""
    q = _as_joint_vector(q)
    r = config.ROBOT
    transforms = [_as_matrix(base)]
    for qi, d, a, alpha, offset in zip(q, r.d, r.a, r.alpha, r.theta_offset):
        transforms.append(transforms[-1] @ dh_transform(qi + offset, d, a, alpha))
    return transforms


def forward_kinematics(q, base=None):
    """Return the flange pose in the world frame."""
    return link_transforms(q, base)[-1]


def camera_pose(q, base=None):
    """Return the camera optical frame pose in the world frame."""
    T_flange_camera = np.array(config.CAMERA.T_flange_camera)
    return forward_kinematics(q, base) @ T_flange_camera


def within_joint_limits(q):
    """Return True if every joint is inside its position limits."""
    q = _as_joint_vector(q)
    r = config.ROBOT
    return bool(np.all(q >= r.q_min) and np.all(q <= r.q_max))