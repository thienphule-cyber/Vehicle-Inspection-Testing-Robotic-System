"""EKF that estimates an inspection target and the camera viewpoint.

State: x = [px, py, pz, nx, ny, nz] in the world frame
    (target position and outward surface normal)
Measurement: pixel (u, v), depth along the optical axis and, optionally,
            the surface normal in the camera frame.
Camera frame: +x right, +y down, +z forward.
"""

import numpy as np

import config

PIXEL_STD = 2.0          # ASSUMED, pixels
DEFAULT_STANDOFF = 0.5   # ASSUMED, metres
GATE = {3: 16.27, 6: 22.46}  # chi-square, 99.9 percent


def default_intrinsics():
    c = config.CAMERA
    return np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1.0]])


def measurement_model(x, T_world_camera, K):
    """Return (z, H): predicted [u, v, depth, normal] and its Jacobian."""
    R, t = T_world_camera[:3, :3], T_world_camera[:3, 3]
    X, Y, Z = R.T @ (x[:3] - t)
    if Z <= 1e-6:
        raise ValueError("target is behind the camera")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    z = np.concatenate([[fx * X / Z + cx, fy * Y / Z + cy, Z], R.T @ x[3:]])
    projection = np.array([[fx / Z, 0, -fx * X / Z**2],
                           [0, fy / Z, -fy * Y / Z**2],
                        [0, 0, 1.0]])
    H = np.zeros((6, 6))
    H[:3, :3] = projection @ R.T
    H[3:, 3:] = R.T
    return z, H


def back_project(u, v, depth, T_world_camera, K):
    """Return the world point seen at pixel (u, v) with the given depth."""
    point = depth * np.linalg.solve(K, [u, v, 1.0])
    return T_world_camera[:3, :3] @ point + T_world_camera[:3, 3]


def look_at(position, target):
    """Camera pose at `position` with the optical axis through `target`."""
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    down = np.array([0.0, 0.0, -1.0])
    if abs(z @ down) > 0.99:  # looking straight up or down
        down = np.array([1.0, 0.0, 0.0])
    y = down - (down @ z) * z
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = position
    return T


class TargetEKF:
    """Random-walk EKF for one inspection target."""

    def __init__(self, K=None):
        self.K = default_intrinsics() if K is None else np.array(K, float)
        e = config.ESTIMATOR
        self.Q = np.diag([e.process_std_position**2] * 3
                         + [e.process_std_orientation**2] * 3)
        self.R = np.diag([PIXEL_STD**2, PIXEL_STD**2,
                        e.measurement_std_position**2]
                         + [e.measurement_std_orientation**2] * 3)
        self.x = None
        self.P = None

    @property
    def initialized(self):
        return self.x is not None

    @property
    def position(self):
        self._require_state()
        return self.x[:3].copy()

    @property
    def normal(self):
        self._require_state()
        return self.x[3:].copy()

    @property
    def position_std(self):
        """Largest position standard deviation in any direction."""
        self._require_state()
        return float(np.sqrt(np.linalg.eigvalsh(self.P[:3, :3])[-1]))

    def converged(self, threshold=0.008):
        return self.initialized and self.position_std < threshold

    def reset(self):
        self.x = self.P = None

    def _require_state(self):
        if not self.initialized:
            raise RuntimeError("no measurement has been processed yet")

    def _initialize(self, z, T):
        R_wc = T[:3, :3]
        position = back_project(*z[:3], T, self.K)
        if len(z) == 6:
            normal = R_wc @ z[3:]
            normal_variance = self.R[3, 3]
        else:  # unknown: assume the surface faces the camera
            normal = T[:3, 3] - position
            normal_variance = 1.0
        normal = normal / np.linalg.norm(normal)
        self.x = np.concatenate([position, normal])
        _, H = measurement_model(self.x, T, self.K)
        J = np.linalg.inv(H[:3, :3])
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = J @ self.R[:3, :3] @ J.T
        self.P[3:, 3:] = normal_variance * np.eye(3)

    def predict(self):
        self._require_state()
        self.P = self.P + self.Q

    def update(self, pixel, depth, T_world_camera, normal_camera=None):
        """Fuse one measurement. Return False if it was rejected."""
        c = config.CAMERA
        u, v = pixel
        if not (np.isfinite([u, v, depth]).all()
                and 0 <= u < c.width and 0 <= v < c.height
                and c.depth_min <= depth <= c.depth_max):
            return False
        z = np.array([u, v, depth], float)
        if normal_camera is not None:
            n = np.asarray(normal_camera, float)
            length = np.linalg.norm(n)
            if not np.isfinite(length) or length < 1e-6:
                return False
            z = np.concatenate([z, n / length])

        T = np.array(getattr(T_world_camera, "A", T_world_camera), float)
        if not self.initialized:
            self._initialize(z, T)
            return True

        size = len(z)
        try:
            predicted, H = measurement_model(self.x, T, self.K)
        except ValueError:
            return False
        H, R = H[:size], self.R[:size, :size]
        innovation = z - predicted[:size]
        S = H @ self.P @ H.T + R
        if innovation @ np.linalg.solve(S, innovation) > GATE[size]:
            return False  # outlier

        gain = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + gain @ innovation
        self.x[3:] /= np.linalg.norm(self.x[3:])
        A = np.eye(6) - gain @ H
        self.P = A @ self.P @ A.T + gain @ R @ gain.T  # Joseph form
        return True

    def viewpoint(self, standoff=DEFAULT_STANDOFF):
        """Desired camera pose: along the normal, facing the target."""
        self._require_state()
        minimum = max(config.SAFETY.min_camera_standoff,
                    config.CAMERA.depth_min)
        standoff = float(np.clip(standoff, minimum, config.CAMERA.depth_max))
        return look_at(self.x[:3] + standoff * self.x[3:], self.x[:3])