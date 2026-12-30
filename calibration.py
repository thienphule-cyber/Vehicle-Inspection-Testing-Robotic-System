"""RGB-D camera calibration.

- Intrinsics and distortion: Zhang's method
- Depth correction: linear fit against board depth
- Depth-to-colour extrinsics: from views of the same board
- Camera-to-flange extrinsics: hand-eye calibration

Transforms are named T_a_b: they map points from frame b to frame a.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import config


@dataclass(frozen=True)
class IntrinsicResult:
    K: np.ndarray            # (3, 3)
    dist: np.ndarray         # [k1, k2, p1, p2]
    T_camera_board: list     # one 4x4 pose per view
    rms_error: float         # pixels


def board_points():
    """Inner corner coordinates on the board plane (N, 3)."""
    cols, rows = config.CALIBRATION.board_inner_corners
    points = np.zeros((cols * rows, 3))
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return points * config.CALIBRATION.square_size


def detect_corners(image):
    """Return chessboard corners (N, 2), or None if the board is not found."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pattern = config.CALIBRATION.board_inner_corners
    found, corners = cv2.findChessboardCorners(gray, pattern)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(float)


def _normalisation(points):
    """Similarity transform that centres and scales 2D points."""
    mean = points.mean(axis=0)
    scale = np.sqrt(2) / np.mean(np.linalg.norm(points - mean, axis=1))
    return np.array([[scale, 0, -scale * mean[0]],
                     [0, scale, -scale * mean[1]],
                    [0, 0, 1]])


def _to_homogeneous(points):
    return np.column_stack([points, np.ones(len(points))])


def estimate_homography(plane_points, image_points):
    """Normalised direct linear transform."""
    T_plane = _normalisation(plane_points)
    T_image = _normalisation(image_points)
    src = _to_homogeneous(plane_points) @ T_plane.T
    dst = _to_homogeneous(image_points) @ T_image.T

    rows = []
    for p, (u, v, _) in zip(src, dst):
        rows.append(np.concatenate([p, np.zeros(3), -u * p]))
        rows.append(np.concatenate([np.zeros(3), p, -v * p]))
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(T_image) @ H @ T_plane
    return H / H[2, 2]


def _constraint(H, i, j):
    a, b = H[:, i], H[:, j]
    return np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1],
                     a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2],
                     a[2] * b[2]])


def zhang_closed_form(homographies):
    """Solve K from the image of the absolute conic (at least 3 views)."""
    V = []
    for H in homographies:
        V.append(_constraint(H, 0, 1))
        V.append(_constraint(H, 0, 0) - _constraint(H, 1, 1))
    B11, B12, B22, B13, B23, B33 = np.linalg.svd(np.array(V))[2][-1]

    den = B11 * B22 - B12**2
    cy = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13**2 + cy * (B12 * B13 - B11 * B23)) / B11
    if lam / B11 <= 0 or lam * B11 / den <= 0:
        raise ValueError("degenerate views: tilt the board in more directions")
    fx = np.sqrt(lam / B11)
    fy = np.sqrt(lam * B11 / den)
    skew = -B12 * fx**2 * fy / lam
    cx = skew * cy / fy - B13 * fx**2 / lam
    return np.array([[fx, skew, cx], [0, fy, cy], [0, 0, 1]])


def _extrinsics(K, H):
    """Board pose in the camera frame from one homography."""
    A = np.linalg.inv(K) @ H
    scale = 1.0 / np.linalg.norm(A[:, 0])
    if A[2, 2] < 0:  # the board must be in front of the camera
        scale = -scale
    r1, r2, t = scale * A[:, 0], scale * A[:, 1], scale * A[:, 2]
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = U @ Vt, t
    return T


def calibrate_intrinsics(image_points, object_points=None):
    """Zhang calibration from a list of (N, 2) corner arrays."""
    if len(image_points) < 3:
        raise ValueError("at least 3 views are required")
    obj = board_points() if object_points is None else object_points
    views = [np.asarray(p, dtype=float).reshape(-1, 2) for p in image_points]

    # Step 1: homographies and closed-form solution (normalised pixels)
    N = _normalisation(np.vstack(views))
    homographies = [estimate_homography(obj[:, :2], p) for p in views]
    K = np.linalg.inv(N) @ zhang_closed_form([N @ H for H in homographies])
    K[0, 1] = 0.0

    # Step 2: initial board poses
    x0 = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0, 0, 0]
    for H in homographies:
        T = _extrinsics(K, H)
        x0 += [*Rotation.from_matrix(T[:3, :3]).as_rotvec(), *T[:3, 3]]

    # Step 3: minimise the reprojection error
    def unpack(x):
        fx, fy, cx, cy = x[:4]
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        return matrix, x[4:8], x[8:].reshape(-1, 6)

    def residuals(x):
        matrix, dist, poses = unpack(x)
        errors = []
        for pose, observed in zip(poses, views):
            projected, _ = cv2.projectPoints(
                obj, pose[:3], pose[3:], matrix, dist)
            errors.append(projected.reshape(-1, 2) - observed)
        return np.concatenate(errors).ravel()

    solution = least_squares(residuals, np.array(x0, dtype=float),
                            method="lm", x_scale="jac")
    K, dist, poses = unpack(solution.x)

    transforms = []
    for pose in poses:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(pose[:3]).as_matrix()
        T[:3, 3] = pose[3:]
        transforms.append(T)
    rms = np.sqrt(np.mean(np.sum(solution.fun.reshape(-1, 2)**2, axis=1)))
    return IntrinsicResult(K, dist.copy(), transforms, float(rms))


def fit_depth_correction(measured, true):
    """Return (scale, offset) so that true = scale * measured + offset."""
    measured = np.asarray(measured, dtype=float).ravel()
    true = np.asarray(true, dtype=float).ravel()
    valid = np.isfinite(measured) & (measured > 0)
    if valid.sum() < 2 or np.ptp(measured[valid]) == 0:
        raise ValueError("need valid depth samples at different distances")
    scale, offset = np.polyfit(measured[valid], true[valid], 1)
    return float(scale), float(offset)


def apply_depth_correction(depth, scale, offset):
    """Correct a depth image in metres. Zero means no measurement."""
    return np.where(depth > 0, scale * depth + offset, 0.0)


def average_transform(transforms):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_matrix(
        [t[:3, :3] for t in transforms]).mean().as_matrix()
    T[:3, 3] = np.mean([t[:3, 3] for t in transforms], axis=0)
    return T


def depth_to_color_extrinsics(T_color_board, T_depth_board):
    """T_color_depth from board poses seen by both sensors at the same time."""
    if len(T_color_board) != len(T_depth_board) or not T_color_board:
        raise ValueError("both sensors need the same, non-zero number of views")
    return average_transform(
        [c @ np.linalg.inv(d) for c, d in zip(T_color_board, T_depth_board)])


def hand_eye_calibration(T_base_flange, T_camera_board):
    """Return T_flange_camera (eye-in-hand, fixed board).

    The flange poses need rotations about at least two different axes.
    """
    if len(T_base_flange) != len(T_camera_board) or len(T_base_flange) < 3:
        raise ValueError("at least 3 matching pose pairs are required")
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in T_base_flange], [T[:3, 3] for T in T_base_flange],
        [T[:3, :3] for T in T_camera_board], [T[:3, 3] for T in T_camera_board],
        method=cv2.CALIB_HAND_EYE_PARK)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t.ravel()
    return X


def save_calibration(path, **arrays):
    data = {key: np.asarray(value).tolist() for key, value in arrays.items()}
    Path(path).write_text(json.dumps(data, indent=2))


def load_calibration(path):
    data = json.loads(Path(path).read_text())
    return {key: np.array(value) for key, value in data.items()}