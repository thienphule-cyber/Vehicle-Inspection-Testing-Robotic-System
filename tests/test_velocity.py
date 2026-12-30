"""Unit tests for velocity.py."""

import numpy as np
import pytest

import config
import fk
import ik
import traj
import velocity

Q = np.array([0.0, 0.3, -0.2, 0.3, 0.8, 0.2])
DT = 0.01


def measured_twist(q_before, q_after):
    return ik.pose_error(fk.forward_kinematics(q_before),
                        fk.forward_kinematics(q_after)) / DT


@pytest.mark.parametrize("axis", range(6))
def test_each_cartesian_axis(axis):
    twist = np.zeros(6)
    twist[axis] = 0.1 if axis < 3 else 0.2
    result = velocity.rmrc_step(Q, twist, DT)
    assert result.scale == 1.0
    np.testing.assert_allclose(measured_twist(Q, result.q), twist, atol=3e-3)


def test_tool_frame():
    result = velocity.rmrc_step(Q, [0, 0, 0.1, 0, 0, 0], DT, frame="tool")
    tool_z = fk.forward_kinematics(Q)[:3, 2]
    np.testing.assert_allclose(
        measured_twist(Q, result.q)[:3], 0.1 * tool_z, atol=3e-3)


def test_cartesian_speed_limit():
    limited = velocity.limit_twist([3, 4, 0, 0, 0, 9])
    assert np.linalg.norm(limited[:3]) == pytest.approx(
        config.CONTROL.v_max_linear)
    assert limited[5] == pytest.approx(config.CONTROL.v_max_angular)


def test_joint_speed_limit():
    result = velocity.rmrc_step(
        Q, np.zeros(6), DT, solver=lambda J, v: np.full(6, 100.0))
    assert result.scale < 1
    assert np.all(np.abs(result.qd) <= np.array(config.ROBOT.qd_max) + 1e-9)


def test_stops_at_joint_position_limit():
    q = Q.copy()
    q[1] = config.ROBOT.q_max[1] - 0.001
    push = np.array([0, 1.0, 0, 0, 0, 0])
    result = velocity.rmrc_step(q, np.zeros(6), 0.1, solver=lambda J, v: push)
    assert result.q[1] == pytest.approx(config.ROBOT.q_max[1])
    assert fk.within_joint_limits(result.q - [0, 1e-12, 0, 0, 0, 0])


def test_follow_straight_line():
    target = fk.forward_kinematics([0.2, 0.4, -0.3, 0.4, 0.9, 0.3])
    path = traj.cartesian_trajectory(
        fk.forward_kinematics(Q), target, speed_scale=0.5)
    result = velocity.follow_trajectory(Q, path)
    assert result.position_error.max() < 2e-3
    assert result.orientation_error.max() < 5e-3
    assert result.position_error[-1] < 5e-4


@pytest.mark.parametrize("options", [{"frame": "camera"}, {"dt": 0.0}])
def test_invalid_options_raise(options):
    with pytest.raises(ValueError):
        velocity.rmrc_step(Q, np.zeros(6), **options)