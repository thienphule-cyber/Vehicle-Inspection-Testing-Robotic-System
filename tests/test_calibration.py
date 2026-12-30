"""Unit tests for calibration.py using synthetic data."""

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import calibration
import config

K_TRUE = np.array([[615.0, 0, 320], [0, 610.0, 240], [0, 0, 1]])
DIST_TRUE = np.array([0.08, -0.12, 0.001, -0.0015])


def transform(euler_deg, translation):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = translation
    return T


def board_poses(count=15, seed=0):
    rng = np.random.default_rng(seed)
    centre = calibration.board_points().mean(axis=0)
    poses = []
    for _ in range(count):
        angles = rng.uniform([-35, -35, -20], [35, 35, 20])
        T = transform(angles, [0, 0, 0])
        position = rng.uniform([-0.07, -0.05, 0.45], [0.07, 0.05, 0.75])
        T[:3, 3] = position - T[:3, :3] @ centre
        poses.append(T)
    return poses


def project(poses, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    views = []
    for T in poses:
        rvec = Rotation.from_matrix(T[:3, :3]).as_rotvec()
        points, _ = cv2.projectPoints(
            calibration.board_points(), rvec, T[:3, 3], K_TRUE, DIST_TRUE)
        points = points.reshape(-1, 2)
        views.append(points + rng.normal(0, noise, points.shape))
    return views


def test_homography():
    H = np.array([[500.0, 20, 100], [-10, 480, 80], [0.1, 0.2, 1]])
    plane = calibration.board_points()[:, :2]
    image = np.column_stack([plane, np.ones(len(plane))]) @ H.T
    image = image[:, :2] / image[:, 2:]
    np.testing.assert_allclose(
        calibration.estimate_homography(plane, image), H, rtol=1e-6)


def test_zhang_exact_data():
    poses = board_poses()
    result = calibration.calibrate_intrinsics(project(poses))
    np.testing.assert_allclose(result.K, K_TRUE, atol=1e-3)
    np.testing.assert_allclose(result.dist, DIST_TRUE, atol=1e-4)
    np.testing.assert_allclose(result.T_camera_board[0], poses[0], atol=1e-4)
    assert result.rms_error < 1e-4


def test_zhang_noisy_data():
    result = calibration.calibrate_intrinsics(
        project(board_poses(), noise=0.2))
    np.testing.assert_allclose(result.K, K_TRUE, rtol=0.02)
    assert result.rms_error < config.CALIBRATION.max_reprojection_error_px


def test_too_few_views():
    with pytest.raises(ValueError):
        calibration.calibrate_intrinsics(project(board_poses(2)))


def test_detect_corners():
    cols, rows = config.CALIBRATION.board_inner_corners
    size = 40
    image = np.full(((rows + 3) * size, (cols + 3) * size), 255, np.uint8)
    for i in range(cols + 1):
        for j in range(rows + 1):
            if (i + j) % 2 == 0:
                x, y = (i + 1) * size, (j + 1) * size
                image[y:y + size, x:x + size] = 0
    corners = calibration.detect_corners(image)
    assert corners is not None and len(corners) == cols * rows
    np.testing.assert_allclose(
        corners.mean(axis=0),
        [(cols + 3) * size / 2 - 0.5, (rows + 3) * size / 2 - 0.5], atol=0.5)


def test_blank_image_has_no_corners():
    assert calibration.detect_corners(np.zeros((480, 640), np.uint8)) is None


def test_depth_correction():
    measured = np.array([0.5, 1.0, 1.5, 2.0])
    scale, offset = calibration.fit_depth_correction(
        measured, 1.02 * measured - 0.01)
    assert (scale, offset) == pytest.approx((1.02, -0.01))
    corrected = calibration.apply_depth_correction(
        np.array([0.0, 1.0]), scale, offset)
    np.testing.assert_allclose(corrected, [0.0, 1.01])


def test_depth_to_color_extrinsics():
    T_true = transform([0.5, -0.3, 0.2], [0.015, 0.001, -0.002])
    color = board_poses(5)
    depth = [np.linalg.inv(T_true) @ T for T in color]
    np.testing.assert_allclose(
        calibration.depth_to_color_extrinsics(color, depth), T_true, atol=1e-9)


def test_hand_eye():
    X_true = transform([2, -3, 5], [0.01, -0.02, 0.06])
    T_base_board = transform([180, 0, 30], [1.0, 0.2, 0.3])
    camera_board = board_poses(10, seed=4)
    base_flange = [
        T_base_board @ np.linalg.inv(T) @ np.linalg.inv(X_true)
        for T in camera_board
    ]
    X = calibration.hand_eye_calibration(base_flange, camera_board)
    np.testing.assert_allclose(X, X_true, atol=1e-6)


def test_save_and_load(tmp_path):
    path = tmp_path / "calibration.json"
    calibration.save_calibration(path, K=K_TRUE, dist=DIST_TRUE)
    data = calibration.load_calibration(path)
    np.testing.assert_allclose(data["K"], K_TRUE)
    np.testing.assert_allclose(data["dist"], DIST_TRUE)