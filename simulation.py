"""Static 3D scene of the vehicle inspection cell (visuals only).

Run:  python simulation.py
Requires the STL files created by get_stl.py.
"""

from math import pi

import spatialgeometry as sg
import swift
from ir_support_extra_robots.robots import ABBIRB2600
from spatialmath import SE3

import config
from get_stl import COLORS, OUTPUT_DIR

# swift-sim 1.1.0 calls _update_pyb(), which spatialgeometry 1.3.0 no longer has.
# It only synchronised a physics engine that this project does not use.
if not hasattr(sg.CollisionShape, "_update_pyb"):
    sg.CollisionShape._update_pyb = lambda self: None

# Scene layout (world frame: z up, vehicle centred at x = 0, y = 0)
LIFT_HEIGHT = 1.20      # height of the tyre contact plane
RAIL_Y = -1.80          # rail runs along one side of the vehicle
CARRIAGE_TOP = 0.20     # robot mounting height (matches get_stl.py)
ROBOT_X = 0.0           # carriage position on the rail
BOARD_POSITION = (3.60, RAIL_Y, 0.80)

# The vehicle is turned so that the sample defects face the robot
VEHICLE_POSE = SE3(0, 0, LIFT_HEIGHT) * SE3.Rz(pi)

VEHICLE_PARTS = (
    "car_body", "car_glass", "car_lights", "tyres", "rims",
    "underbody", "exhaust", "suspension",
    "defect_scratch", "defect_dent", "defect_crack", "defect_rust",
)


class Simulation:
    """Build and display the scene. Other modules may move the objects."""

    def __init__(self):
        self.env = None
        self.robot = None
        self.carriage = None
        self.camera = None
        self.objects = {}

    def launch(self, **launch_options):
        self._check_stl_files()
        self.env = swift.Swift()
        self.env.launch(realtime=True, **launch_options)
        self._add_floor()
        self._add_lift_and_rail()
        self._add_vehicle()
        self._add_robot()
        self._add_calibration_station()
        self.env.step(0.05)
        return self.env

    def _check_stl_files(self):
        names = [n for n in COLORS if not (OUTPUT_DIR / f"{n}.stl").exists()]
        if names:
            raise FileNotFoundError(
                f"Missing STL files {names}. Run: python get_stl.py"
            )

    def _add_mesh(self, name, pose):
        mesh = sg.Mesh(str(OUTPUT_DIR / f"{name}.stl"),
                    pose=pose, color=COLORS[name])
        self.env.add(mesh)
        self.objects[name] = mesh
        return mesh

    def _add_cuboid(self, name, size, position, color):
        shape = sg.Cuboid(scale=list(size), pose=SE3(*position), color=color)
        self.env.add(shape)
        self.objects[name] = shape

    def _add_floor(self):
        self._add_cuboid("floor", (9.0, 6.0, 0.02), (0.0, -0.5, -0.011),
                        (0.55, 0.57, 0.58, 1.0))
        # Yellow safety lines around the cell
        yellow = (0.95, 0.80, 0.05, 1.0)
        for i, y in enumerate((-3.0, 1.9)):
            self._add_cuboid(f"line_x{i}", (7.6, 0.08, 0.004),
                            (0.0, y, 0.002), yellow)
        for i, x in enumerate((-3.8, 3.8)):
            self._add_cuboid(f"line_y{i}", (0.08, 4.9, 0.004),
                            (x, -0.55, 0.002), yellow)

    def _add_lift_and_rail(self):
        self._add_mesh("lift_posts", SE3())
        self._add_mesh("lift_runways", SE3(0, 0, LIFT_HEIGHT))
        self._add_mesh("rail", SE3(0, RAIL_Y, 0))
        self.carriage = self._add_mesh("carriage", SE3(ROBOT_X, RAIL_Y, 0))

    def _add_vehicle(self):
        for name in VEHICLE_PARTS:
            self._add_mesh(name, VEHICLE_POSE)

    def _add_robot(self):
        base = SE3(ROBOT_X, RAIL_Y, CARRIAGE_TOP) * SE3.Rz(pi / 2)
        self.robot = ABBIRB2600(base=base)
        self.robot.q = list(config.ROBOT.q_home)
        self.robot.add_to_env(self.env)
        flange = SE3(self.robot.fkine(self.robot.q).A, check=False)
        self.camera = self._add_mesh("camera", flange)

    def _add_calibration_station(self):
        x, y, z = BOARD_POSITION
        dark = (0.25, 0.25, 0.27, 1.0)
        self._add_cuboid("stand_top", (0.40, 0.40, 0.03),
                        (x, y, z - 0.02), dark)
        self._add_cuboid("stand_leg", (0.08, 0.08, z - 0.035),
                        (x, y, (z - 0.035) / 2), dark)
        for name in ("board_white", "board_black"):
            self._add_mesh(name, SE3(x, y, z))


def main():
    simulation = Simulation()
    env = simulation.launch()
    env.set_camera_pose([3.5, -5.0, 3.2], [0.0, -0.5, 1.0])
    print("Simulation is running. Press Ctrl+C to stop.")
    try:
        while True:
            env.step(0.05)
    except KeyboardInterrupt:
        print("Simulation stopped.")


if __name__ == "__main__":
    main()