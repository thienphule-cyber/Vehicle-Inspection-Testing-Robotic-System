"""Singularity assessment with manipulability and an adaptive DLS solver."""

from dataclasses import dataclass

import numpy as np

import config
import ik


@dataclass(frozen=True)
class SingularityState:
    manipulability: float
    min_singular_value: float
    level: str      # "normal", "warning" or "critical"
    damping: float  # DLS damping factor (lambda)


def manipulability(J):
    """Yoshikawa measure: the product of the singular values of J."""
    return float(np.prod(np.linalg.svd(J, compute_uv=False)))


def classify(w):
    """Return the singularity level for a manipulability value."""
    if w < config.CONTROL.manipulability_critical:
        return "critical"
    if w < config.CONTROL.manipulability_warning:
        return "warning"
    return "normal"


def damping_factor(w):
    """Nakamura-Hanafusa damping: zero when safe, lambda_max when singular."""
    threshold = config.CONTROL.manipulability_warning
    if w >= threshold:
        return 0.0
    return config.CONTROL.dls_lambda_max * (1.0 - max(w, 0.0) / threshold)


def analyze_jacobian(J):
    singular_values = np.linalg.svd(J, compute_uv=False)
    w = float(np.prod(singular_values))
    return SingularityState(w, float(singular_values[-1]),
                            classify(w), damping_factor(w))


def analyze(q, base=None):
    """Assess the robot configuration q."""
    return analyze_jacobian(ik.jacobian(q, base))


def dls_solve(J, twist):
    """Return joint velocities: J^T (J J^T + lambda^2 I)^-1 twist.

    Use as: velocity.rmrc_step(q, twist, solver=singularity.dls_solve)
    """
    damping = damping_factor(manipulability(J))
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), twist)