"""Unit tests for ik.py."""

import numpy as np
import pytest

import config
import fk
import ik

Q_MIN = np.array(config.ROBOT.q_min)
Q_MAX = np.array(config.ROBOT.q_max)


def assert_reaches(result, actual, target):
    assert result.success, result
    assert fk.within_joint_limits(result.q)
    error = ik.pose_error(actual, target)
    assert np.linalg.norm(error[:3]) < 1e-4
    assert np.linalg.norm(error[3:]) < 1e-3


def test_jacobian_matches_finite_difference():
    q = np.array([0.3, 0.2, -0.4, 0.5, 0.6, -0.7])
    J = ik.jacobian(q)
    step = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = step
        numeric = ik.pose_error(
            fk.forward_kinematics(q - dq), fk.forward_kinematics(q + dq)
        ) / (2 * step)
        np.testing.assert_allclose(J[:, i], numeric, atol=1e-5)


@pytest.mark.parametrize("index", range(20))
def test_random_reachable_poses(index):
    rng = np.random.default_rng(index)
    q_true = rng.uniform(0.7 * Q_MIN, 0.7 * Q_MAX)
    target = fk.forward_kinematics(q_true)
    result = ik.inverse_kinematics(target)
    assert_reaches(result, fk.forward_kinematics(result.q), target)


def test_nearby_start_gives_nearby_solution():
    q_true = np.array([0.2, 0.3, -0.2, 0.1, 0.5, 0.2])
    target = fk.forward_kinematics(q_true)
    result = ik.inverse_kinematics(target, q0=q_true + 0.05)
    assert_reaches(result, fk.forward_kinematics(result.q), target)
    np.testing.assert_allclose(result.q, q_true, atol=1e-2)


def test_with_base_transform():
    base = np.eye(4)
    base[:3, 3] = [0.5, -1.8, 0.2]
    target = fk.forward_kinematics([0.4, 0.2, -0.3, 0.2, 0.5, 0.1], base)
    result = ik.inverse_kinematics(target, base=base)
    assert_reaches(result, fk.forward_kinematics(result.q, base), target)


def test_camera_target():
    target = fk.camera_pose([0.3, 0.3, -0.3, 0.2, 0.6, 0.0])
    result = ik.inverse_kinematics_camera(target)
    assert_reaches(result, fk.camera_pose(result.q), target)


def test_unreachable_target_reports_failure():
    target = np.eye(4)
    target[:3, 3] = [5.0, 0.0, 1.0]
    result = ik.inverse_kinematics(target, restarts=2, max_iterations=50)
    assert not result.success
    assert result.position_error > 1.0
    assert fk.within_joint_limits(result.q)


def test_invalid_target_raises():
    with pytest.raises(ValueError):
        ik.inverse_kinematics(np.zeros((4, 4)))