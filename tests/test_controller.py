"""Unit tests for controller.py."""

import numpy as np
import pytest

import config
import controller
import fk
import traj

Q = np.array([0.0, 0.3, -0.2, 0.3, 0.8, 0.2])
Q_GOAL = np.array([0.2, 0.4, -0.3, 0.4, 0.9, 0.3])
DT = 0.02


def test_proportional_term():
    pid = controller.PID(controller.PIDGains(kp=2, ki=0, kd=0), size=2)
    np.testing.assert_allclose(pid.update([0.1, -0.2], DT), [0.2, -0.4])


def test_derivative_term():
    gains = controller.PIDGains(kp=0, ki=0, kd=1, derivative_filter=0)
    pid = controller.PID(gains, size=1)
    assert pid.update([0.0], 0.1)[0] == 0.0
    assert pid.update([0.1], 0.1)[0] == pytest.approx(1.0)


def test_anti_windup_and_output_limit():
    gains = controller.PIDGains(kp=10, ki=1, integral_zone=np.inf)
    pid = controller.PID(gains, size=1, output_limit=1.0)
    for _ in range(100):
        output = pid.update([1.0], DT)
    assert output[0] == 1.0
    assert pid.integral[0] == 0.0


def test_integral_removes_constant_disturbance():
    pid = controller.PID(size=1)
    x, target, drift = 0.0, 0.03, -0.02
    for _ in range(1500):
        x += (pid.update([target - x], DT)[0] + drift) * DT
    assert x == pytest.approx(target, abs=1e-4)


def test_reset():
    pid = controller.PID(size=1)
    pid.update([0.01], DT)
    pid.reset()
    assert pid.integral[0] == 0.0 and pid.previous_error is None


def test_move_to_target():
    control = controller.CartesianController()
    target = fk.forward_kinematics(Q_GOAL)
    path, success = control.move_to(Q, target)
    assert success
    assert control.reached(path[-1], target)
    assert all(fk.within_joint_limits(q) for q in path)
    qd = np.diff(path, axis=0) / config.CONTROL.dt
    assert np.all(np.abs(qd) <= np.array(config.ROBOT.qd_max) + 1e-6)


def test_follow_trajectory():
    target = fk.forward_kinematics(Q_GOAL)
    path = traj.cartesian_trajectory(
        fk.forward_kinematics(Q), target, speed_scale=0.5)
    control = controller.CartesianController()
    q_path = control.follow_trajectory(Q, path)
    errors = [np.linalg.norm(control.error(q, T)[:3])
            for q, T in zip(q_path, path.poses)]
    assert max(errors) < 3e-3


@pytest.mark.parametrize("error, dt", [([0.0] * 6, 0.0), ([np.nan] * 6, DT)])
def test_invalid_input_raises(error, dt):
    with pytest.raises(ValueError):
        controller.PID().update(error, dt)