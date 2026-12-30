"""Collision detection by geometric intersection (no bounding boxes).

Robot links are capsules (segment + radius). Obstacles are triangle meshes.
A link collides when its axis intersects a triangle, or passes closer to it
than the link radius plus the safety margin.

Limitation: obstacles are treated as surfaces. A capsule lying completely
inside a closed mesh is not detected, so always check the whole path.
"""

import numpy as np

import config
import fk

EPS = 1e-12

LINK_NAMES = ("base", "upper_arm", "elbow", "forearm", "wrist", "camera")
LINK_RADII = (0.20, 0.13, 0.13, 0.09, 0.06, 0.05)  # ASSUMED

# Non-neighbouring link pairs that can physically touch
SELF_PAIRS = ((0, 3), (0, 4), (0, 5), (1, 4), (1, 5))


def _dot(u, v):
    return np.sum(u * v, axis=-1)


def segment_intersects_triangles(p0, p1, triangles):
    """Moller-Trumbore test. Return a boolean mask for triangles (M, 3, 3)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    direction = p1 - p0
    e1, e2 = b - a, c - a
    h = np.cross(direction, e2)
    det = _dot(e1, h)
    valid = np.abs(det) > EPS  # parallel segments are handled by distances
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
    s = p0 - a
    u = inv * _dot(s, h)
    q = np.cross(s, e1)
    v = inv * (q @ direction)
    t = inv * _dot(e2, q)
    return valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def segment_distances(p0, p1, q0, q1):
    """Shortest distance from segment p0-p1 to each segment q0[i]-q1[i]."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = max(float(d1 @ d1), EPS)
    e = np.maximum(_dot(d2, d2), EPS)
    b = d2 @ d1
    c = r @ d1
    f = _dot(d2, r)

    denom = a * e - b * b
    s = np.where(denom > EPS,
                 np.clip((b * f - c * e) / np.maximum(denom, EPS), 0, 1), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), s)
    s = np.where(t > 1, np.clip((b - c) / a, 0, 1), s)
    t = np.clip(t, 0, 1)

    closest_p = p0 + s[:, None] * d1
    closest_q = q0 + t[:, None] * d2
    return np.linalg.norm(closest_p - closest_q, axis=1)


def point_triangle_distances(p, triangles):
    """Distance from a point to each triangle."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(length, EPS)[:, None]
    height = _dot(p - a, normal)
    projection = p - height[:, None] * normal

    inside = length > EPS
    edge_distance = np.full(len(triangles), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        inside &= _dot(np.cross(end - start, projection - start), normal) >= 0
        edge = end - start
        t = np.clip(_dot(p - start, edge) / np.maximum(_dot(edge, edge), EPS), 0, 1)
        nearest = start + t[:, None] * edge
        edge_distance = np.minimum(edge_distance,
                                np.linalg.norm(p - nearest, axis=1))
    return np.where(inside, np.abs(height), edge_distance)


def segment_triangle_distance(p0, p1, triangles):
    """Shortest distance between a segment and a triangle mesh."""
    if np.any(segment_intersects_triangles(p0, p1, triangles)):
        return 0.0
    distances = [point_triangle_distances(p0, triangles),
                point_triangle_distances(p1, triangles)]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        distances.append(
            segment_distances(p0, p1, triangles[:, i], triangles[:, j]))
    return float(np.min(distances))


def link_segments(q, base=None):
    """Return the (start, end) points of every robot capsule."""
    transforms = fk.link_transforms(q, base)
    points = [transforms[i][:3, 3] for i in (0, 1, 2, 3, 4, 6)]
    points.append(fk.camera_pose(q, base)[:3, 3])
    return list(zip(points[:-1], points[1:]))


def self_collisions(q, base=None, radii=LINK_RADII):
    """Return the names of link pairs that collide with each other."""
    segments = link_segments(q, base)
    hits = []
    for i, j in SELF_PAIRS:
        start, end = segments[j]
        distance = segment_distances(*segments[i], start[None], end[None])[0]
        if distance <= radii[i] + radii[j]:
            hits.append((LINK_NAMES[i], LINK_NAMES[j]))
    return hits


def environment_collisions(q, obstacles, base=None,
                        margin=config.SAFETY.collision_margin):
    """Return (link, obstacle) pairs. obstacles maps name -> (M, 3, 3)."""
    segments = link_segments(q, base)
    hits = []
    # The base capsule is skipped because it rests on the floor or carriage
    for index in range(1, len(segments)):
        for name, triangles in obstacles.items():
            distance = segment_triangle_distance(*segments[index], triangles)
            if distance <= LINK_RADII[index] + margin:
                hits.append((LINK_NAMES[index], name))
    return hits


def in_collision(q, obstacles, base=None,
                margin=config.SAFETY.collision_margin):
    return bool(self_collisions(q, base)
                or environment_collisions(q, obstacles, base, margin))


def first_collision_on_path(q_path, obstacles, base=None,
                            margin=config.SAFETY.collision_margin,
                            max_joint_step=np.radians(2)):
    """Return the index of the first unsafe path segment, or None.

    Extra configurations are interpolated so thin obstacles are less likely
    to be skipped between two waypoints.
    """
    q_path = np.atleast_2d(np.asarray(q_path, dtype=float))
    if len(q_path) == 1:
        return 0 if in_collision(q_path[0], obstacles, base, margin) else None
    for i, (start, end) in enumerate(zip(q_path[:-1], q_path[1:])):
        steps = max(int(np.ceil(np.max(np.abs(end - start)) / max_joint_step)), 1)
        for alpha in np.linspace(0, 1, steps + 1):
            q = start + alpha * (end - start)
            if in_collision(q, obstacles, base, margin):
                return i
    return None


def rectangle(corners):
    """Two triangles from four corners given in order."""
    a, b, c, d = np.asarray(corners, dtype=float)
    return np.array([[a, b, c], [a, c, d]])


def load_triangles(path, pose=None):
    """Load an STL file and move its triangles to the given pose."""
    import trimesh

    mesh = trimesh.load_mesh(path)
    if pose is not None:
        mesh.apply_transform(np.array(getattr(pose, "A", pose), dtype=float))
    return np.array(mesh.triangles)


def scene_obstacles():
    """Obstacles placed exactly as in simulation.py."""
    from spatialmath import SE3

    import simulation as sim
    from get_stl import OUTPUT_DIR

    poses = {name: sim.VEHICLE_POSE for name in sim.VEHICLE_PARTS
            if not name.startswith("defect_")}
    poses["lift_posts"] = SE3()
    poses["lift_runways"] = SE3(0, 0, sim.LIFT_HEIGHT)
    obstacles = {name: load_triangles(OUTPUT_DIR / f"{name}.stl", pose)
                for name, pose in poses.items()}
    obstacles["floor"] = rectangle(
        [(-5, -4, 0), (5, -4, 0), (5, 3, 0), (-5, 3, 0)])
    return obstacles