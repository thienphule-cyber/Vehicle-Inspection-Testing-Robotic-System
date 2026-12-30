"""Unit tests for estimator.py."""

import numpy as np
import pytest

import config
import estimator

TARGET = np.array([0.4, -0.9, 1.7])
NORMAL = np.array([0.0, -1.0, 0.0])
K = estimator.default_intrinsics()


def camera(offset=(0.0, 0.0, 0.0)):
    position = TARGET + 0.6 * NORMAL + np.array(offset)
    return estimator.look_at(position, TARGET)


def observe(T, rng=None):
    x = np.concatenate([TARGET, NORMAL])
    z = estimator.measurement_model(x, T, K)[0]
    if rng is not None:
        z = z + rng.normal(0, [1.0, 1.0, 0.005, 0.02, 0.02, 0.02])
    return z[:2], z[2], z[3:]


def feed(ekf, count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        T = camera(rng.uniform(-0.1, 0.1, 3))
        pixel, depth, normal = observe(T, rng)
        if ekf.initialized:
            ekf.predict()
        ekf.update(pixel, depth, T, normal)


def test_jacobian_matches_finite_difference():
    x = np.concatenate([TARGET, NORMAL])
    T = camera((0.1, 0.05, -0.08))
    H = estimator.measurement_model(x, T, K)[1]
    step = 1e-6
    for i in range(6):
        dx = np.zeros(6)
        dx[i] = step
        numeric = (estimator.measurement_model(x + dx, T, K)[0]
                   - estimator.measurement_model(x - dx, T, K)[0]) / (2 * step)
        np.testing.assert_allclose(H[:, i], numeric, atol=1e-4)


def test_first_measurement_initializes_exactly():
    ekf = estimator.TargetEKF()
    pixel, depth, normal = observe(camera())
    assert ekf.update(pixel, depth, camera(), normal)
    np.testing.assert_allclose(ekf.position, TARGET, atol=1e-9)
    np.testing.assert_allclose(ekf.normal, NORMAL, atol=1e-9)


def test_noisy_measurements_converge():
    ekf = estimator.TargetEKF()
    feed(ekf, 50)
    assert np.linalg.norm(ekf.position - TARGET) < 0.01
    assert ekf.normal @ NORMAL > np.cos(np.radians(3))
    assert ekf.converged()


def test_predict_and_update_change_uncertainty():
    ekf = estimator.TargetEKF()
    feed(ekf, 1)
    first = np.trace(ekf.P)
    ekf.predict()
    assert np.trace(ekf.P) > first
    feed(ekf, 10)
    assert np.trace(ekf.P) < first
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)


def test_outlier_is_rejected():
    ekf = estimator.TargetEKF()
    feed(ekf, 10)
    before = ekf.x.copy()
    pixel, depth, normal = observe(camera())
    assert not ekf.update(pixel, depth + 0.5, camera(), normal)
    np.testing.assert_allclose(ekf.x, before)


@pytest.mark.parametrize(
    "pixel, depth",
    [((-5, 100), 1.0), ((100, 100), 0.0), ((100, 100), np.nan)])
def test_invalid_measurement_is_ignored(pixel, depth):
    ekf = estimator.TargetEKF()
    assert not ekf.update(pixel, depth, camera())
    assert not ekf.initialized


def test_viewpoint_faces_the_target():
    ekf = estimator.TargetEKF()
    pixel, depth, normal = observe(camera())
    ekf.update(pixel, depth, camera(), normal)
    T = ekf.viewpoint(0.5)
    np.testing.assert_allclose(T[:3, 3], TARGET + 0.5 * NORMAL, atol=1e-9)
    np.testing.assert_allclose(T[:3, 2], -NORMAL, atol=1e-9)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    distance = np.linalg.norm(ekf.viewpoint(0.01)[:3, 3] - TARGET)
    assert distance == pytest.approx(config.SAFETY.min_camera_standoff)


@pytest.mark.parametrize("direction", [(0, 0, 1), (0, 0, -1)])
def test_look_straight_up_or_down(direction):
    T = estimator.look_at(TARGET + 0.5 * np.array(direction), TARGET)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)


def test_viewpoint_before_measurement_raises():
    with pytest.raises(RuntimeError):
        estimator.TargetEKF().viewpoint()