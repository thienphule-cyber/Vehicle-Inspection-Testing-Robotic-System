"""Cartesian PID controller that drives RMRC.

pose error -> PID -> twist [vx, vy, vz, wx, wy, wz] -> RMRC with DLS
"""

from dataclasses import dataclass

import numpy as np

import config
import fk
import ik
import singularity
import velocity


@dataclass(frozen=True)
class PIDGains:  # ASSUMED: tune in simulation
    kp: float = 2.0
    ki: float = 0.5
    kd: float = 0.05
    integral_limit: float = 0.1
    integral_zone: float = 0.05      # integrate only when |error| is below this
    derivative_filter: float = 0.02  # time constant in seconds


class PID:
    """Element-wise PID with anti-windup and a filtered derivative."""

    def __init__(self, gains=PIDGains(), size=6, output_limit=np.inf):
        self.gains = gains
        self.size = size
        self.output_limit = np.broadcast_to(output_limit, (size,)).astype(float)
        self.reset()

    def reset(self):
        self.integral = np.zeros(self.size)
        self.derivative = np.zeros(self.size)
        self.previous_error = None

    def update(self, error, dt, feedforward=None):
        if dt <= 0:
            raise ValueError("dt must be positive")
        error = np.asarray(error, dtype=float)
        if error.shape != (self.size,) or not np.all(np.isfinite(error)):
            raise ValueError(f"error must contain {self.size} finite values")
        g = self.gains

        if self.previous_error is not None:
            raw = (error - self.previous_error) / dt
            alpha = dt / (g.derivative_filter + dt)
            self.derivative += alpha * (raw - self.derivative)
        self.previous_error = error.copy()

        near = np.abs(error) < g.integral_zone
        candidate = np.clip(self.integral + near * error * dt,
                            -g.integral_limit, g.integral_limit)

        output = g.kp * error + g.ki * candidate + g.kd * self.derivative
        if feedforward is not None:
            output = output + feedforward

        # Anti-windup: freeze the integral while pushing into the limit
        windup = (np.abs(output) > self.output_limit) & (output * error > 0)
        self.integral = np.where(windup, self.integral, candidate)
        return np.clip(output, -self.output_limit, self.output_limit)


class CartesianController:
    """Move the flange to a target pose or along a Cartesian trajectory."""

    def __init__(self, gains=PIDGains(), base=None,
                solver=singularity.dls_solve):
        limit = [config.CONTROL.v_max_linear] * 3
        limit += [config.CONTROL.v_max_angular] * 3
        self.pid = PID(gains, output_limit=limit)
        self.base = base
        self.solver = solver

    def reset(self):
        self.pid.reset()

    def error(self, q, target):
        T = np.array(getattr(target, "A", target), dtype=float)
        return ik.pose_error(fk.forward_kinematics(q, self.base), T)

    def reached(self, q, target):
        error = self.error(q, target)
        return bool(
            np.linalg.norm(error[:3]) < config.CONTROL.position_tolerance
            and np.linalg.norm(error[3:]) < config.CONTROL.orientation_tolerance)

    def step(self, q, target, dt=config.CONTROL.dt, feedforward=None):
        """Return a velocity.StepResult after one control cycle."""
        twist = self.pid.update(self.error(q, target), dt, feedforward)
        return velocity.rmrc_step(q, twist, dt, self.base, solver=self.solver)

    def move_to(self, q0, target, dt=config.CONTROL.dt, timeout=20.0):
        """Return (joint path, success). Stops once the target is reached."""
        self.reset()
        path = [np.array(q0, dtype=float)]
        for _ in range(int(timeout / dt)):
            if self.reached(path[-1], target):
                return np.array(path), True
            path.append(self.step(path[-1], target, dt).q)
        return np.array(path), self.reached(path[-1], target)

    def follow_trajectory(self, q0, trajectory):
        """Track a traj.CartesianTrajectory. Return the joint path (N, 6)."""
        self.reset()
        path = [np.array(q0, dtype=float)]
        for k in range(len(trajectory.t) - 1):
            dt = trajectory.t[k + 1] - trajectory.t[k]
            feedforward = 0.5 * (trajectory.twist[k] + trajectory.twist[k + 1])
            result = self.step(path[-1], trajectory.poses[k + 1], dt,
                            feedforward)
            path.append(result.q)
        return np.array(path)