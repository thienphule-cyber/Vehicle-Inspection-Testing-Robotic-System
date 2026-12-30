"""Unit tests for visual_servoing.py."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import config
import estimator
import fk
import ik
import visual_servoing

Q = np.array([0.0, 0.3, -0.2, 0.3, 0.8, 0.2])
Q_GOAL = np.array([0.2, 0.4, -0.3, 0.4, 0.9, 0.3])


def test_camera_motion_matches_requested_twist():
    servo = visual_servoing.PBVS()
    target = fk.camera_pose(Q_GOAL)
    dt = 0.01
    q_next = servo.step(Q, target, dt).q
    measured = ik.pose_error(fk.camera_pose(Q), fk.camera_pose(q_next)) / dt
    np.testing.assert_allclose(measured, servo.camera_twist(Q, target),
                            atol=3e-3)


def test_converges_to_fixed_viewpoint():
    servo = visual_servoing.PBVS()
    target = fk.camera_pose(Q_GOAL)
    result = servo.servo(Q, target)
    assert result.success and result.reason == "converged"
    assert result.position_error < config.CONTROL.position_tolerance
    assert result.orientation_error < config.CONTROL.orientation_tolerance
    assert all(fk.within_joint_limits(q) for q in result.path)

    errors = [servo.errors(q, target)[0] for q in result.path]
    assert np.all(np.diff(errors) < 1e-4)


def test_already_at_target():
    result = visual_servoing.PBVS().servo(Q, fk.camera_pose(Q))
    assert result.success and len(result.path) == 1


def test_lost_target():
    result = visual_servoing.PBVS().servo(Q, lambda q: None)
    assert not result.success and result.reason == "lost_target"
    assert len(result.path) == 1


def test_unsafe_move_is_not_executed():
    result = visual_servoing.PBVS().servo(
        Q, fk.camera_pose(Q_GOAL), is_safe=lambda q: False)
    assert result.reason == "unsafe"
    np.testing.assert_allclose(result.path, [Q])


def test_timeout_and_callback():
    visited = []
    result = visual_servoing.PBVS().servo(
        Q, fk.camera_pose(Q_GOAL), timeout=0.1, on_step=visited.append)
    assert result.reason == "timeout"
    assert len(visited) == len(result.path) - 1


def test_servo_with_ekf_estimate():
    start = fk.camera_pose(Q)
    point = start[:3, 3] + 0.7 * start[:3, 2]
    tilt = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    normal = -tilt @ start[:3, 2]
    ekf = estimator.TargetEKF()

    def estimate(q):
        T = fk.camera_pose(q)
        x = np.concatenate([point, normal])
        z = estimator.measurement_model(x, T, ekf.K)[0]
        if ekf.initialized:
            ekf.predict()
        ekf.update(z[:2], z[2], T, z[3:])
        return ekf.viewpoint(0.5) if ekf.initialized else None

    result = visual_servoing.PBVS().servo(Q, estimate)
    assert result.success, result.reason
    camera = fk.camera_pose(result.path[-1])
    np.testing.assert_allclose(camera[:3, 3], point + 0.5 * normal, atol=0.01)


def test_invalid_gain_raises():
    with pytest.raises(ValueError):
        visual_servoing.PBVS(gain=0)