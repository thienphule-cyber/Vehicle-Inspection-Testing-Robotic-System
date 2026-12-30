"""Virtual RGB-D camera: a small software rasteriser (no OpenGL needed)."""

import numpy as np

import config

NEAR = 0.05
SKY_BGR = (120, 120, 120)


def _clip_near(points):
    """Clip a camera-frame polygon against the near plane."""
    output = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        if a[2] >= NEAR:
            output.append(a)
        if (a[2] >= NEAR) != (b[2] >= NEAR):
            output.append(a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(output)


class VirtualCamera:
    def __init__(self, meshes):
        """meshes: list of (triangles (M, 3, 3) in world frame, RGBA colour)."""
        self.triangles = np.concatenate([m for m, _ in meshes])
        self.colors = np.concatenate(
            [np.tile(np.array(c[2::-1]) * 255, (len(m), 1)) for m, c in meshes])
        normals = np.cross(self.triangles[:, 1] - self.triangles[:, 0],
                        self.triangles[:, 2] - self.triangles[:, 0])
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        self.normals = normals / np.maximum(length, 1e-12)

    def render(self, T_world_camera):
        """Return (BGR image, depth in metres with 0 = no surface)."""
        c = config.CAMERA
        image = np.full((c.height, c.width, 3), SKY_BGR, np.uint8)
        inverse_depth = np.zeros((c.height, c.width))
        R, t = T_world_camera[:3, :3], T_world_camera[:3, 3]
        local = (self.triangles - t) @ R

        rays = self.triangles.mean(axis=1) - t
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        shade = 0.75 + 0.25 * np.abs(np.sum(rays * self.normals, axis=1))

        for index in np.nonzero(local[:, :, 2].max(axis=1) > NEAR)[0]:
            polygon = local[index]
            if polygon[:, 2].min() < NEAR:
                polygon = _clip_near(polygon)
            u = c.fx * polygon[:, 0] / polygon[:, 2] + c.cx
            v = c.fy * polygon[:, 1] / polygon[:, 2] + c.cy
            if (u.max() < 0 or u.min() >= c.width
                    or v.max() < 0 or v.min() >= c.height):
                continue
            color = (self.colors[index] * shade[index]).astype(np.uint8)
            for i in range(1, len(polygon) - 1):  # triangle fan
                ids = [0, i, i + 1]
                self._fill(image, inverse_depth, u[ids], v[ids],
                        1.0 / polygon[ids, 2], color)

        depth = np.divide(1.0, inverse_depth, out=np.zeros_like(inverse_depth),
                        where=inverse_depth > 0)
        return image, depth.astype(np.float32)

    @staticmethod
    def _fill(image, inverse_depth, u, v, w, color):
        height, width = inverse_depth.shape
        x0, x1 = max(int(u.min()), 0), min(int(np.ceil(u.max())), width - 1)
        y0, y1 = max(int(v.min()), 0), min(int(np.ceil(v.max())), height - 1)
        area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
        if x1 < x0 or y1 < y0 or abs(area) < 1e-9:
            return
        x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        b1 = ((x - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (y - v[0])) / area
        b2 = ((u[1] - u[0]) * (y - v[0]) - (x - u[0]) * (v[1] - v[0])) / area
        b0 = 1 - b1 - b2
        value = b0 * w[0] + b1 * w[1] + b2 * w[2]
        region = inverse_depth[y0:y1 + 1, x0:x1 + 1]
        visible = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6) & (value > region)
        region[visible] = value[visible]
        image[y0:y1 + 1, x0:x1 + 1][visible] = color


def load_scene():
    """Meshes placed as in simulation.py."""
    import collision
    import simulation as sim
    from get_stl import COLORS, OUTPUT_DIR

    obstacles = collision.scene_obstacles()
    meshes = []
    for name, triangles in obstacles.items():
        color = COLORS.get(name, (0.55, 0.57, 0.58, 1.0))
        meshes.append((triangles, color))
    for name in sim.VEHICLE_PARTS:
        if name.startswith("defect_"):
            meshes.append((collision.load_triangles(
                OUTPUT_DIR / f"{name}.stl", sim.VEHICLE_POSE), COLORS[name]))
    return VirtualCamera(meshes), obstacles