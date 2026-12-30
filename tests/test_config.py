"""Unit tests for config.py."""

import numpy as np
import pytest

import config


def dh_forward(q):
    """Return the flange pose using standard DH parameters."""
    r = config.ROBOT
    T = np.eye(4)
    for qi, d, a, alpha, offset in zip(q, r.d, r.a, r.alpha, r.theta_offset):
        ct, st = np.cos(qi + offset), np.sin(qi + offset)
        ca, sa = np.cos(alpha), np.sin(alpha)
        T = T @ np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ])
    return T


@pytest.mark.parametrize(
    "name", ["d", "a", "alpha", "theta_offset", "q_min", "q_max", "qd_max", "q_home"]
)
def test_robot_vectors_have_one_value_per_joint(name):
    assert len(getattr(config.ROBOT, name)) == config.ROBOT.dof


def test_joint_limits_and_home_pose():
    r = config.ROBOT
    for low, home, high in zip(r.q_min, r.q_home, r.q_max):
        assert low < high
        assert low <= home <= high
    assert all(v > 0 for v in r.qd_max)


def test_zero_pose_matches_datasheet_drawing():
    position = dh_forward(np.zeros(6))[:3, 3]
    np.testing.assert_allclose(position, [1.030, 0.0, 1.260], atol=1e-9)


def test_wrist_reach_and_height_match_datasheet():
    r = config.ROBOT
    forearm = np.hypot(r.a[2], r.d[3])
    assert r.a[0] + r.a[1] + forearm == pytest.approx(1.653, abs=1e-3)
    assert r.d[0] + r.a[1] + forearm == pytest.approx(1.948, abs=1e-3)


def test_dh_matches_ir_support_model():
    module = pytest.importorskip("ir_support_extra_robots.robots")
    model = module.ABBIRB2600()
    r = config.ROBOT
    for i, link in enumerate(model.links):
        assert link.d == pytest.approx(r.d[i])
        assert link.a == pytest.approx(r.a[i])
        assert link.alpha == pytest.approx(r.alpha[i])
        assert link.offset == pytest.approx(r.theta_offset[i])
        np.testing.assert_allclose(link.qlim, [r.q_min[i], r.q_max[i]], atol=1e-6)


def test_camera_parameters():
    c = config.CAMERA
    assert c.fx > 0 and c.fy > 0
    assert 0 < c.cx < c.width and 0 < c.cy < c.height
    assert 0 < c.depth_min < c.depth_max
    assert c.mass_kg <= config.ROBOT.payload_kg

    T = np.array(c.T_flange_camera)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    np.testing.assert_allclose(T[3], [0, 0, 0, 1])


def test_thresholds_are_consistent():
    control = config.CONTROL
    assert 0 < control.manipulability_critical < control.manipulability_warning
    assert control.dt > 0 and control.dls_lambda_max > 0
    assert 0 < config.VISION.confidence_threshold < 1
    assert 0 < config.VISION.nms_iou_threshold < 1
    assert config.RAIL.x_min < config.RAIL.x_max
    assert config.SAFETY.min_camera_standoff >= config.CAMERA.depth_min


def test_five_inspection_tasks():
    assert len(set(config.INSPECTION_TASKS)) == 5