"""Unit tests for singularity.py."""

import numpy as np
import pytest

import config
import ik
import singularity
import velocity

REGULAR = np.array([0.0, 0.3, -0.2, 0.3, 0.8, 0.2])
WRIST = np.array([0.0, 0.3, -0.2, 0.3, 0.0, 0.2])
NEAR_WRIST = np.array([0.0, 0.3, -0.2, 0.3, 0.001, 0.2])
# Elbow is fully stretched when q3 = -atan2(d4, a3)
ELBOW = np.array(
    [0.0, 0.3, -np.arctan2(config.ROBOT.d[3], config.ROBOT.a[2]),
    0.3, 0.8, 0.2])


def test_manipulability_equals_determinant():
    J = ik.jacobian(REGULAR)
    assert singularity.manipulability(J) == pytest.approx(
        abs(np.linalg.det(J)))


@pytest.mark.parametrize("q", [WRIST, ELBOW])
def test_singular_configurations(q):
    state = singularity.analyze(q)
    assert state.manipulability < 1e-9
    assert state.level == "critical"
    assert state.damping == pytest.approx(config.CONTROL.dls_lambda_max)


def test_regular_configuration():
    state = singularity.analyze(REGULAR)
    assert state.level == "normal"
    assert state.damping == 0.0


def test_levels_and_damping():
    warning = config.CONTROL.manipulability_warning
    critical = config.CONTROL.manipulability_critical
    middle = (warning + critical) / 2
    assert singularity.classify(2 * warning) == "normal"
    assert singularity.classify(middle) == "warning"
    assert singularity.classify(critical / 2) == "critical"
    assert (singularity.damping_factor(critical / 2)
            > singularity.damping_factor(middle)
            > singularity.damping_factor(warning) == 0.0)


def test_dls_is_exact_away_from_singularity():
    J = ik.jacobian(REGULAR)
    twist = np.array([0.1, -0.05, 0.02, 0.1, 0.0, -0.1])
    np.testing.assert_allclose(J @ singularity.dls_solve(J, twist), twist,
                            atol=1e-9)


def test_dls_limits_velocity_near_singularity():
    J = ik.jacobian(NEAR_WRIST)
    U = np.linalg.svd(J)[0]
    twist = 0.1 * U[:, -1]  # the hardest direction to move in
    damped = np.linalg.norm(singularity.dls_solve(J, twist))
    exact = np.linalg.norm(np.linalg.solve(J, twist))
    damping = singularity.analyze_jacobian(J).damping
    assert damped <= 0.1 / (2 * damping) + 1e-9
    assert damped < 0.1 * exact


def test_works_with_rmrc_at_exact_singularity():
    result = velocity.rmrc_step(
        WRIST, [0.05, 0.05, 0.05, 0.1, 0.1, 0.1],
        solver=singularity.dls_solve)
    assert np.all(np.isfinite(result.q))
    assert np.all(np.abs(result.qd) <= np.array(config.ROBOT.qd_max) + 1e-9)