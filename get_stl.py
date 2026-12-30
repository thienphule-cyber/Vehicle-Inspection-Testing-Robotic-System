"""Generate STL visual meshes that the robot libraries do not provide.

Run:  python get_stl.py
Output: assets/stl/*.stl (units: metres)

Frames
- Vehicle parts, defects and lift runways: origin at the vehicle centre on the
tyre contact plane, +x forward, +z up.
- lift_posts, rail: origin on the floor at the centre of the part.
- carriage: origin on the floor, its top face is the robot mounting height.
- camera: robot flange frame, +z pointing out of the flange.
- checkerboard: origin at the board centre, pattern facing +z.
"""

from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import annulus, box, cylinder, icosphere
from trimesh.transformations import rotation_matrix

import config

OUTPUT_DIR = Path(__file__).resolve().parent / "assets" / "stl"

# STL files store no colour, so simulation.py should use these values
COLORS = {
    "car_body": (0.70, 0.05, 0.05, 1.0),
    "car_glass": (0.20, 0.35, 0.45, 1.0),
    "car_lights": (0.95, 0.90, 0.60, 1.0),
    "tyres": (0.05, 0.05, 0.05, 1.0),
    "rims": (0.75, 0.75, 0.78, 1.0),
    "underbody": (0.25, 0.25, 0.27, 1.0),
    "exhaust": (0.50, 0.45, 0.40, 1.0),
    "suspension": (0.90, 0.60, 0.05, 1.0),
    "lift_posts": (0.10, 0.25, 0.70, 1.0),
    "lift_runways": (0.35, 0.35, 0.38, 1.0),
    "rail": (0.45, 0.45, 0.48, 1.0),
    "carriage": (0.95, 0.75, 0.05, 1.0),
    "camera": (0.12, 0.12, 0.12, 1.0),
    "board_white": (0.95, 0.95, 0.95, 1.0),
    "board_black": (0.02, 0.02, 0.02, 1.0),
    "defect_scratch": (0.90, 0.90, 0.90, 1.0),
    "defect_dent": (0.35, 0.02, 0.02, 1.0),
    "defect_crack": (0.02, 0.02, 0.02, 1.0),
    "defect_rust": (0.55, 0.27, 0.07, 1.0),
}


def make_box(size, center, angle=0.0, axis=(0, 1, 0)):
    """Box with optional rotation about its own centre."""
    transform = rotation_matrix(angle, axis)
    transform[:3, 3] = center
    return box(extents=size, transform=transform)


def make_cylinder(radius, length, center, axis="z"):
    """Cylinder aligned with the x, y or z axis."""
    rotations = {
        "x": rotation_matrix(np.pi / 2, (0, 1, 0)),
        "y": rotation_matrix(np.pi / 2, (1, 0, 0)),
        "z": np.eye(4),
    }
    transform = rotations[axis].copy()
    transform[:3, 3] = center
    return cylinder(radius=radius, height=length, sections=32, transform=transform)


def merge(meshes):
    return trimesh.util.concatenate(meshes)


def prism(profile_xz, width):
    """Convex side profile extruded across the vehicle width."""
    points = [(x, side * width / 2, z) for side in (-1, 1) for x, z in profile_xz]
    return trimesh.convex.convex_hull(np.array(points))


def car_body():
    lower = prism(
        [(-2.25, 0.35), (-2.25, 0.90), (-1.50, 0.98),
        (1.00, 0.95), (2.20, 0.75), (2.25, 0.35)],
        width=1.80,
    )
    corners = []
    for side in (-1, 1):
        corners += [(-1.35, side * 0.87, 0.95), (0.95, side * 0.87, 0.95),
                    (-0.85, side * 0.70, 1.45), (0.25, side * 0.70, 1.45)]
    cabin = trimesh.convex.convex_hull(np.array(corners))
    return merge([lower, cabin])


def car_glass():
    meshes = []
    # Side windows follow the sloping cabin walls
    window = [(-1.15, 1.02), (0.72, 1.02), (0.22, 1.39), (-0.83, 1.39)]
    for side in (-1, 1):
        points = []
        for x, z in window:
            half_width = 0.87 - (z - 0.95) / 0.50 * 0.17
            points += [(x, side * (half_width + offset), z)
                    for offset in (-0.002, 0.006)]
        meshes.append(trimesh.convex.convex_hull(np.array(points)))
    # Windscreen and rear window
    for x_bottom, x_top in ((0.95, 0.25), (-1.35, -0.85)):
        dx, dz = x_top - x_bottom, 0.50
        angle = np.arctan2(dx, dz)
        normal = np.array([dz, 0.0, -dx]) / np.hypot(dx, dz)
        if x_bottom < 0:
            normal = -normal
        center = np.array([(x_bottom + x_top) / 2, 0.0, 1.20]) + 0.004 * normal
        meshes.append(make_box((0.008, 1.30, 0.72 * np.hypot(dx, dz)),
                            center, angle))
    return merge(meshes)


def car_lights():
    return merge([
        make_box((0.04, 0.35, 0.12), (x, y, 0.65))
        for x in (-2.26, 2.26) for y in (-0.60, 0.60)
    ])


def wheel_positions():
    return [(x, y, 0.33) for x in (-1.45, 1.45) for y in (-0.83, 0.83)]


def tyres():
    meshes = []
    for position in wheel_positions():
        transform = rotation_matrix(np.pi / 2, (1, 0, 0))
        transform[:3, 3] = position
        meshes.append(annulus(r_min=0.21, r_max=0.33, height=0.24,
                            sections=32, transform=transform))
    return merge(meshes)


def rims():
    return merge([make_cylinder(0.21, 0.20, p, "y") for p in wheel_positions()])


def underbody():
    return merge([
        make_box((2.20, 1.30, 0.03), (0.0, 0.0, 0.335)),     # floor pan
        make_box((0.60, 0.55, 0.20), (1.60, 0.0, 0.27)),     # engine sump
        make_box((0.45, 0.30, 0.16), (1.05, 0.0, 0.26)),     # gearbox
        make_box((0.60, 0.75, 0.14), (-0.80, 0.15, 0.25)),   # fuel tank
        make_cylinder(0.035, 1.80, (-0.10, 0.0, 0.29), "x"), # drive shaft
    ])


def exhaust():
    return merge([
        make_cylinder(0.045, 3.30, (-0.45, -0.35, 0.23), "x"),
        make_cylinder(0.11, 0.55, (-1.85, -0.35, 0.25), "x"),
        make_cylinder(0.07, 0.35, (0.55, -0.35, 0.24), "x"),
    ])


def suspension():
    meshes = []
    for x in (-1.45, 1.45):
        meshes.append(make_cylinder(0.035, 1.45, (x, 0.0, 0.33), "y"))
        for y in (-0.62, 0.62):
            meshes.append(make_cylinder(0.065, 0.28, (x, y, 0.47)))
    return merge(meshes)


def lift_posts():
    return merge([
        make_box((0.18, 0.18, 2.40), (x, y, 1.20))
        for x in (-2.75, 2.75) for y in (-1.10, 1.10)
    ])


def lift_runways():
    meshes = [make_box((5.30, 0.34, 0.08), (0.0, y, -0.04))
            for y in (-0.83, 0.83)]
    meshes += [make_box((0.14, 2.20, 0.10), (x, 0.0, -0.13))
            for x in (-2.75, 2.75)]
    return merge(meshes)


def rail_length():
    return config.RAIL.x_max - config.RAIL.x_min + 0.80


def rail():
    length = rail_length()
    meshes = [make_box((length, 0.08, 0.10), (0.0, y, 0.05))
            for y in (-0.25, 0.25)]
    meshes += [make_box((0.10, 0.70, 0.04), (x, 0.0, 0.02))
            for x in np.linspace(-length / 2 + 0.05, length / 2 - 0.05, 8)]
    return merge(meshes)


def carriage():
    return make_box((0.70, 0.70, 0.10), (0.0, 0.0, 0.15))  # top at z = 0.20


def camera():
    # Front face matches the optical centre offset defined in config.py
    front = config.CAMERA.T_flange_camera[2][3]
    meshes = [make_box((0.10, 0.04, 0.035), (0.0, 0.0, front - 0.0195)),
            make_cylinder(0.035, front - 0.037, (0, 0, (front - 0.037) / 2))]
    meshes += [make_cylinder(0.009, 0.004, (x, 0.0, front - 0.002))
            for x in (-0.03, 0.0, 0.03)]
    return merge(meshes)


def checkerboard():
    """Return (white backing, black squares) built from the calibration config."""
    cols, rows = (n + 1 for n in config.CALIBRATION.board_inner_corners)
    s = config.CALIBRATION.square_size
    white = make_box(((cols + 2) * s, (rows + 2) * s, 0.004), (0, 0, 0))
    black = [
        make_box((s, s, 0.001),
                 ((i - (cols - 1) / 2) * s, (j - (rows - 1) / 2) * s, 0.0025))
        for i in range(cols) for j in range(rows) if (i + j) % 2 == 0
    ]
    return white, merge(black)


def defects():
    """Sample defects on the flat left side of the body (y = +0.90)."""
    y = 0.902
    scratch = make_box((0.25, 0.004, 0.006), (0.55, y, 0.68), np.radians(15))
    crack = merge([
        make_box((0.08, 0.004, 0.004), (x, y, z), np.radians(a))
        for x, z, a in ((-0.55, 0.60, 35), (-0.49, 0.595, -40), (-0.43, 0.61, 30))
    ])
    dent = icosphere(subdivisions=3, radius=1.0)
    dent.apply_scale((0.07, 0.005, 0.05))
    dent.apply_translation((0.0, y, 0.55))
    rust = []
    for x, z, r in ((-1.00, 0.48, 0.035), (-0.96, 0.50, 0.025), (-1.04, 0.46, 0.020)):
        rust.append(make_cylinder(r, 0.004, (x, y, z), "y"))
    return {
        "defect_scratch": scratch,
        "defect_dent": dent,
        "defect_crack": crack,
        "defect_rust": merge(rust),
    }


def build_meshes():
    white, black = checkerboard()
    builders = (car_body, car_glass, car_lights, tyres, rims, underbody,
                exhaust, suspension, lift_posts, lift_runways, rail,
                carriage, camera)
    meshes = {builder.__name__: builder() for builder in builders}
    meshes.update(board_white=white, board_black=black, **defects())
    return meshes


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, mesh in build_meshes().items():
        path = OUTPUT_DIR / f"{name}.stl"
        mesh.export(path)
        print(f"Saved {path.name:22s} {len(mesh.faces):6d} faces")


if __name__ == "__main__":
    main()