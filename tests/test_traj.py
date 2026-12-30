"""Unit tests for traj.py."""

import numpy as np
import pytest

import config
import fk
import traj

Q_A = np.array(config.ROBOT.q_home)
Q_B = np.array([1.0, 0.4, -0.5, 0.8, 0.9, -1.2])
METHODS = ["quintic", "trapezoidal"]


@pytest.mark.parametrize("method", METHODS)
def test_joint_endpoints_start_and_stop(method):
    result = traj.joint_trajectory(Q_A, Q_B, method=method)
    np.testing.assert_allclose(result.q[0], Q_A, atol=1e-12)
    np.testing.assert_allclose(result.q[-1], Q_B, atol=1e-12)
    np.testing.assert_allclose(result.qd[[0, -1]], 0, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_joint_limits_are_respected(method):
    result = traj.joint_trajectory(Q_A, Q_B, method=method, speed_scale=0.5)
    v_max = 0.5 * np.array(config.ROBOT.qd_max)
    assert np.all(np.abs(result.qd) <= v_max + 1e-9)
    assert np.all(np.abs(result.qdd) <= traj.DEFAULT_QDD_MAX + 1e-9)
    assert all(fk.within_joint_limits(q) for q in result.q)
    np.testing.assert_allclose(np.diff(result.t), config.CONTROL.dt)


def test_velocity_matches_position_derivative():
    result = traj.joint_trajectory(Q_A, Q_B)
    numeric = np.gradient(result.q, result.t, axis=0)
    np.testing.assert_allclose(numeric[1:-1], result.qd[1:-1], atol=0.01)


def test_no_motion():
    result = traj.joint_trajectory(Q_A, Q_A)
    np.testing.assert_allclose(result.q, np.tile(Q_A, (len(result.t), 1)))
    np.testing.assert_allclose(result.qd, 0)


def test_waypoints():
    result = traj.waypoint_trajectory([Q_A, Q_B, Q_A])
    assert np.all(np.diff(result.t) > 0)
    np.testing.assert_allclose(result.q[0], Q_A, atol=1e-12)
    np.testing.assert_allclose(result.q[-1], Q_A, atol=1e-12)
    assert np.min(np.linalg.norm(result.q - Q_B, axis=1)) < 1e-12


@pytest.mark.parametrize("method", METHODS)
def test_cartesian_straight_line(method):
    T_start = fk.forward_kinematics(Q_A)
    T_end = fk.forward_kinematics([0.3, 0.2, -0.2, 0.2, 0.7, 0.1])
    result = traj.cartesian_trajectory(T_start, T_end, method=method)

    np.testing.assert_allclose(result.poses[0], T_start, atol=1e-9)
    np.testing.assert_allclose(result.poses[-1], T_end, atol=1e-9)

    direction = T_end[:3, 3] - T_start[:3, 3]
    direction /= np.linalg.norm(direction)
    offsets = result.poses[:, :3, 3] - T_start[:3, 3]
    np.testing.assert_allclose(np.cross(offsets, direction), 0, atol=1e-9)

    linear = np.linalg.norm(result.twist[:, :3], axis=1)
    angular = np.linalg.norm(result.twist[:, 3:], axis=1)
    assert linear.max() <= config.CONTROL.v_max_linear + 1e-9
    assert angular.max() <= config.CONTROL.v_max_angular + 1e-9


@pytest.mark.parametrize(
    "options", [{"method": "cubic"}, {"speed_scale": 0}, {"dt": -0.1}]
)
def test_invalid_options_raise(options):
    with pytest.raises(ValueError):
        traj.joint_trajectory(Q_A, Q_B, **options)


def test_out_of_limit_target_raises():
    with pytest.raises(ValueError):
        traj.joint_trajectory(Q_A, [0, 3.0, 0, 0, 0, 0])