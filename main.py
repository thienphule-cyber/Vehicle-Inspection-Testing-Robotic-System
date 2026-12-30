"""Run the whole inspection from the GUI Start button.

Run:  python main.py                 (GUI + Swift)
    python main.py --no-swift      (GUI only)
    python main.py --recalibrate   (ignore the saved calibration)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from spatialmath import SE3

import calibration
import camera
import collision
import config
import controller
import estimator
import fk
import get_stl
import gui
import ik
import postprocessing
import preprocessing
import recognition
import singularity
import traj
import velocity
import visual_servoing

RAIL_Y, CARRIAGE_TOP = -1.80, 0.20           # same layout as simulation.py
BOARD_POSITION = (3.60, RAIL_Y, 0.80)        # same as simulation.py
STOW = np.radians([0, -40, 40, 0, 30, 0])    # compact pose for travelling
TUCK = np.radians([0, -60, 60, 0, 30, 0])    # turns past the lift post
TUCK_BOARD = np.radians([-90, -60, 60, 0, 30, 0])
SIDE_Y = -0.90                               # vehicle side facing the robot
WHEEL_X = (-1.45, 1.45)
WHEEL_Z = 1.53
RESULTS = Path(__file__).resolve().parent / "results"

# (camera position, point to look at) in the world frame
DEFAULT_PLAN = {
    "exterior": [((x, SIDE_Y - 0.65, 1.77), (x, SIDE_Y, 1.77))
                for x in (-1.0, -0.5, 0.0, 0.5, 1.0)],
    "undercarriage": [((x, -0.35, 0.95), (x, -0.35, 1.53))
                    for x in (-0.8, 0.0, 0.8)],
    "component": [((x, -1.90, WHEEL_Z), (x, -0.95, WHEEL_Z))
                for x in WHEEL_X],
}


def base_pose(x):
    return np.array([[0.0, -1.0, 0.0, x], [1.0, 0.0, 0.0, RAIL_Y],
                    [0.0, 0.0, 1.0, CARRIAGE_TOP], [0.0, 0.0, 0.0, 1.0]])


def load_world():
    """Create missing STL files and return (virtual camera, obstacles)."""
    if any(not (get_stl.OUTPUT_DIR / f"{n}.stl").exists()
        for n in get_stl.COLORS):
        get_stl.main()
    view, obstacles = camera.load_scene()

    # Add the calibration board to the camera view and the obstacles
    board = [(collision.load_triangles(get_stl.OUTPUT_DIR / f"{name}.stl",
                                    SE3(*BOARD_POSITION)),
            get_stl.COLORS[name])
            for name in ("board_white", "board_black")]
    extra = camera.VirtualCamera(board)
    for attribute in ("triangles", "colors", "normals"):
        setattr(view, attribute, np.concatenate(
            [getattr(view, attribute), getattr(extra, attribute)]))
    obstacles["board"] = extra.triangles
    return view, obstacles


def board_view_pose(index):
    """Camera pose number `index`, looking down at the calibration board."""
    centre = np.array(BOARD_POSITION) + [0.0, 0.0, 0.003]
    tilt = np.radians((15, 25, 35)[index % 3])
    azimuth = np.radians(137.5 * index)
    distance = (0.48, 0.55)[index % 2]
    roll = (-25, 0, 25)[(index // 3) % 3]

    position = centre + distance * np.array(
        [np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth),
        np.cos(tilt)])
    z = (centre - position) / distance
    x = np.array([0.0, -1.0, 0.0])
    x -= (x @ z) * z
    x /= np.linalg.norm(x)

    T = np.eye(4)
    R = np.column_stack([x, np.cross(z, x), z])
    T[:3, :3] = R @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
    T[:3, 3] = position
    return T


def surface_normal(detection, depth, K):
    """Normal (camera frame) of a plane fitted around the detection."""
    x, y, w, h = detection.bbox
    v0, u0 = max(y - 10, 0), max(x - 10, 0)
    patch = depth[v0:y + h + 10, u0:x + w + 10]
    valid = (patch > 0) & (np.abs(patch - detection.depth) < 0.05)
    v, u = np.nonzero(valid)
    if len(u) < 10:
        return np.array([0.0, 0.0, -1.0])
    z = patch[v, u]
    points = np.column_stack([(u + u0 - K[0, 2]) * z / K[0, 0],
                              (v + v0 - K[1, 2]) * z / K[1, 1], z])
    normal = np.linalg.svd(points - points.mean(axis=0),
                        full_matrices=False)[2][-1]
    return -normal if normal[2] > 0 else normal


class Mission:
    """The inspection process as a generator: one `next()` per control tick."""

    def __init__(self, view, obstacles, plan=None, log=print,
                task=lambda name: None, show=lambda image: None,
                results_dir=RESULTS, calibrate=False, recalibrate=False):
        self.view, self.obstacles = view, obstacles
        self.plan = DEFAULT_PLAN if plan is None else plan
        self.log, self.task, self.show = log, task, show
        self.results_dir = Path(results_dir)
        self.calibrate, self.recalibrate = calibrate, recalibrate
        self.q, self.x = STOW.copy(), 0.0
        self.K = estimator.default_intrinsics()
        self.T_flange_camera = np.array(config.CAMERA.T_flange_camera)
        self.calibration_rms = None
        self.candidates, self.defects, self.skipped = [], [], []
        self.wheels_found = []

    # ---- sensing -----------------------------------------------------------
    def camera_pose(self):
        """True pose of the virtual camera."""
        return fk.camera_pose(self.q, base_pose(self.x))

    def capture(self):
        """Return (estimated camera pose, frame, unique detections)."""
        image, depth = self.view.render(self.camera_pose())
        frame = preprocessing.preprocess(image, depth)
        found = postprocessing.process_detections(recognition.recognize(frame))
        self.show(postprocessing.draw_detections(frame.image, found))
        flange = fk.forward_kinematics(self.q, base_pose(self.x))
        return flange @ self.T_flange_camera, frame, found

    def locate(self, detection, T):
        u, v = detection.center
        return estimator.back_project(u, v, detection.depth, T, self.K)

    # ---- motion ------------------------------------------------------------
    def is_safe(self, q, x=None):
        x = self.x if x is None else x
        return not collision.in_collision(q, self.obstacles, base_pose(x))

    def path_is_free(self, waypoints, x):
        return collision.first_collision_on_path(
            waypoints, self.obstacles, base_pose(x)) is None

    def follow(self, waypoints):
        for start, end in zip(waypoints[:-1], waypoints[1:]):
            if np.allclose(start, end):
                continue
            for q in traj.joint_trajectory(start, end).q[1:]:
                self.q = q
                yield

    def move_rail(self, x):
        step = config.RAIL.v_max * config.CONTROL.dt
        count = int(np.ceil(abs(x - self.x) / step))
        for value in np.linspace(self.x, x, count + 1)[1:]:
            self.x = float(value)
            yield

    def retract(self):
        """Return to STOW along the reverse of a checked straight joint path."""
        yield from self.follow([self.q, STOW])

    def goto(self, position, target):
        """Stow, move the rail, then move the arm. Return True on success."""
        T_goal = estimator.look_at(np.array(position, float), target)
        for offset in (0.0, -0.6, 0.6, -0.9, 0.9):
            x = float(np.clip(position[0] + offset,
                            config.RAIL.x_min, config.RAIL.x_max))
            solution = ik.inverse_kinematics_camera(
                T_goal, q0=STOW, base=base_pose(x),
                restarts=6, max_iterations=80)
            if not solution.success:
                continue
            if not self.path_is_free([STOW, solution.q], x):
                continue
            yield from self.retract()
            yield from self.move_rail(x)
            yield from self.follow([STOW, solution.q])
            return True
        return False

    # ---- calibration -------------------------------------------------------
    def run_calibration(self, views_to_try=48, views_wanted=22):
        """Find K (Zhang) and the flange-to-camera transform (hand-eye)."""
        path = self.results_dir / "calibration.json"
        if path.exists() and not self.recalibrate:
            data = calibration.load_calibration(path)
            self.K, self.T_flange_camera = data["K"], data["X"]
            self.calibration_rms = float(data["rms"])
            self.log("Loaded saved calibration")
            return

        self.log("Calibrating camera...")
        yield from self.retract()
        x = config.RAIL.x_max
        yield from self.move_rail(x)
        approach = [STOW, TUCK, TUCK_BOARD]
        if not self.path_is_free(approach, x):
            raise RuntimeError("calibration: path to the board is blocked")
        yield from self.follow(approach)

        base = base_pose(x)
        visited = list(approach)
        corners, flanges = [], []
        for index in range(views_to_try):
            if len(corners) >= views_wanted:
                break
            solution = ik.inverse_kinematics_camera(
                board_view_pose(index), q0=self.q, base=base,
                restarts=4, max_iterations=80)
            yield
            if not (solution.success
                    and self.path_is_free([self.q, solution.q], x)):
                continue
            yield from self.follow([self.q, solution.q])
            visited.append(solution.q)

            image, _ = self.view.render(self.camera_pose())
            self.show(image)
            found = calibration.detect_corners(image)
            if found is not None:
                corners.append(found)
                flanges.append(fk.forward_kinematics(self.q, base))
            yield

        if len(corners) < config.CALIBRATION.min_views:
            raise RuntimeError(f"calibration: only {len(corners)} usable views")
        result = calibration.calibrate_intrinsics(corners)
        if result.rms_error > config.CALIBRATION.max_reprojection_error_px:
            raise RuntimeError(f"calibration: RMS {result.rms_error:.2f} px")
        transform = calibration.hand_eye_calibration(
            flanges, result.T_camera_board)
        nominal = np.array(config.CAMERA.T_flange_camera)
        if np.linalg.norm(transform[:3, 3] - nominal[:3, 3]) > 0.02:
            raise RuntimeError("calibration: hand-eye result is not plausible")

        self.K, self.T_flange_camera = result.K, transform
        self.calibration_rms = result.rms_error
        self.results_dir.mkdir(parents=True, exist_ok=True)
        calibration.save_calibration(
            path, K=result.K, X=transform, dist=result.dist,
            rms=result.rms_error)
        self.log(f"Calibration done, RMS {result.rms_error:.3f} px")
        yield from self.follow(visited[::-1])  # return along the checked path

    # ---- inspection tasks --------------------------------------------------
    def _inspect_views(self, task, handle):
        for position, target in self.plan.get(task, []):
            if not (yield from self.goto(position, target)):
                self.skipped.append(f"{task} at x={target[0]:.2f}")
                self.log(f"Skipped {task} viewpoint x={target[0]:.2f}")
                continue
            yield
            handle(*self.capture())
            yield

    def _on_exterior(self, T, frame, found):
        for d in found:
            if d.label not in config.VISION.defect_classes:
                continue
            point = self.locate(d, T)
            if any(np.hypot(point[0] - x, point[2] - WHEEL_Z) < 0.37
                for x in WHEEL_X):
                continue  # wheels are checked by the component task
            entry = {"label": d.label, "point": point, "detection": d,
                    "pose": T, "normal": surface_normal(d, frame.depth, self.K)}
            for i, other in enumerate(self.candidates):
                if (other["label"] == d.label
                        and np.linalg.norm(other["point"] - point) < 0.12):
                    if d.confidence > other["detection"].confidence:
                        self.candidates[i] = entry
                    break
            else:
                self.candidates.append(entry)
                self.log(f"Candidate {d.label} at {np.round(point, 2)}")

    def _on_underbody(self, T, frame, found):
        self.results_dir.mkdir(parents=True, exist_ok=True)
        name = f"underbody_{T[0, 3]:+.2f}.png"
        cv2.imwrite(str(self.results_dir / name), frame.image)
        self.log(f"Saved {name}")

    def _on_component(self, T, frame, found):
        present = any(d.label == "wheel" for d in found)
        self.wheels_found.append(present)
        self.log(f"Wheel {'detected' if present else 'NOT detected'}")

    def align(self, target_camera, timeout=3.0):
        """Fine alignment of the camera with the Cartesian PID controller."""
        pid = controller.CartesianController(base=base_pose(self.x))
        target = target_camera @ np.linalg.inv(
            np.array(config.CAMERA.T_flange_camera))
        for _ in range(int(timeout / config.CONTROL.dt)):
            if pid.reached(self.q, target):
                return
            q_next = pid.step(self.q, target).q
            if not self.is_safe(q_next):
                self.log("PID stopped before a collision")
                return
            self.q = q_next
            yield

    def confirm(self, candidate):
        """EKF + PBVS + PID: approach one candidate and confirm it."""
        ekf = estimator.TargetEKF(self.K)
        first = candidate["detection"]
        ekf.update(first.center, first.depth, candidate["pose"],
                candidate["normal"])
        approach = ekf.viewpoint(0.65)
        if not (yield from self.goto(approach[:3, 3], ekf.position)):
            self.skipped.append(f"confirm {candidate['label']}")
            self.log(f"Cannot reach {candidate['label']}")
            return

        servo = visual_servoing.PBVS(base=base_pose(self.x))
        images, detections = [], []

        def measure():
            T, frame, found = self.capture()
            matches = [
                d for d in found if d.label == candidate["label"]
                and np.linalg.norm(self.locate(d, T) - ekf.position) < 0.12]
            if matches:
                best = max(matches, key=lambda d: d.confidence)
                ekf.predict()
                ekf.update(best.center, best.depth, T,
                        surface_normal(best, frame.depth, self.K))
                images.append(frame.image)
                detections.append([best])

        measure()
        for tick in range(int(15.0 / config.CONTROL.dt)):
            target = ekf.viewpoint(0.5)
            if servo.reached(self.q, target):
                break
            q_next = servo.step(self.q, target).q
            if not self.is_safe(q_next):
                self.log("PBVS stopped before a collision")
                break
            self.q = q_next
            if tick % 25 == 24:
                measure()
            yield
        yield from self.align(ekf.viewpoint(0.5))
        measure()

        selected = postprocessing.select_images(images, detections)
        if not selected:
            self.log(f"{candidate['label']} not confirmed")
            return
        self.results_dir.mkdir(parents=True, exist_ok=True)
        name = f"defect_{len(self.defects) + 1}_{candidate['label']}.png"
        best = selected[0]
        cv2.imwrite(str(self.results_dir / name),
                    postprocessing.draw_detections(best.image, best.detections))
        self.defects.append({
            "type": candidate["label"],
            "position_m": [round(float(v), 3) for v in ekf.position],
            "length_m": round(best.detections[0].length, 3),
            "confidence": round(best.detections[0].confidence, 2),
            "image": name,
        })
        self.log(f"Confirmed {candidate['label']}")

    def report(self):
        missing_wheel = not all(self.wheels_found)
        if self.defects or missing_wheel:
            verdict = "FAIL"
        else:
            verdict = "INCOMPLETE" if self.skipped else "PASS"
        result = {"verdict": verdict, "defects": self.defects,
                "wheels_detected": self.wheels_found,
                "skipped": self.skipped,
                "calibration_rms_px": self.calibration_rms}
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "report.json").write_text(
            json.dumps(result, indent=2))
        self.log(f"Verdict: {verdict}, {len(self.defects)} defect(s)")
        return result

    def run(self):
        self.candidates, self.defects, self.skipped = [], [], []
        self.wheels_found = []
        if self.calibrate:
            yield from self.run_calibration()
        for name, handle in (("exterior", self._on_exterior),
                            ("undercarriage", self._on_underbody),
                            ("component", self._on_component)):
            self.task(name)
            yield from self._inspect_views(name, handle)
        self.task("defect_detection")
        for candidate in self.candidates:
            yield from self.confirm(candidate)
        self.task("final_quality")
        yield from self.retract()
        return self.report()


class App:
    """Connect the GUI, the mission and (optionally) the Swift scene."""

    def __init__(self, window, mission, simulation=None):
        from PySide6.QtCore import QTimer

        self.window, self.mission, self.simulation = window, mission, simulation
        mission.log, mission.task = window.add_log, window.set_task
        mission.show = window.set_camera_image
        self.process = None
        self.paused_q = None
        self.singular_level = "normal"

        window.start_requested.connect(self.start)
        window.estop_requested.connect(self.stop)
        window.reset_requested.connect(self.reset)
        window.pause_toggled.connect(self.pause)
        window.joints_changed.connect(self.jog_joints)

        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(config.CONTROL.dt * 1000))
        self.refresh()

    def start(self):
        self.process = self.mission.run()

    def stop(self):
        self.process = None

    def reset(self):
        """Simulation reset: put the robot back at the start state."""
        self.process = self.paused_q = None
        self.mission.q, self.mission.x = STOW.copy(), 0.0
        self.refresh()

    def pause(self, paused):
        if paused:
            self.paused_q = self.mission.q.copy()
            return
        if self.paused_q is None:
            return
        if not np.allclose(self.paused_q, self.mission.q):
            path = [self.mission.q, self.paused_q]
            if not self.mission.path_is_free(path, self.mission.x):
                self.window.add_log("Cannot return safely: move closer first")
                self.window.set_state(gui.PAUSED)
                return
            self.process = self._resume(path, self.process)
        self.paused_q = None

    def _resume(self, path, process):
        yield from self.mission.follow(path)
        yield from process

    def jog_joints(self, angles):
        q = np.array(angles)
        if fk.within_joint_limits(q) and self.mission.is_safe(q):
            self.mission.q = q
            self.refresh()
        else:
            self.window.add_log("Move blocked: collision or joint limit")
            self.window.set_joint_angles(self.mission.q)

    def jog_twist(self):
        twist = np.array(self.window.twist())
        if not np.any(twist):
            return False
        result = velocity.rmrc_step(
            self.mission.q, twist, base=base_pose(self.mission.x),
            solver=singularity.dls_solve)
        if self.mission.is_safe(result.q):
            self.mission.q = result.q
            return True
        return False

    def monitor_singularity(self):
        state = singularity.analyze(self.mission.q)
        if state.level != self.singular_level:
            self.singular_level = state.level
            self.window.add_log(
                f"Singularity {state.level}, w={state.manipulability:.3f}")

    def tick(self):
        state = self.window.state
        if state == gui.RUNNING and self.process is not None:
            try:
                next(self.process)
            except StopIteration:
                self.process = None
                self.window.set_state(gui.IDLE)
            except Exception as error:  # stop safely and show the cause
                self.process = None
                self.window.add_log(f"ERROR: {error!r}")
                self.window.set_state(gui.ESTOPPED)
            self.refresh()
        elif state in (gui.IDLE, gui.PAUSED) and self.jog_twist():
            self.refresh()

    def refresh(self):
        self.window.set_joint_angles(self.mission.q)
        self.monitor_singularity()
        if self.simulation is None:
            return
        sim, base = self.simulation, base_pose(self.mission.x)
        sim.robot.base = SE3(base, check=False)
        sim.robot.q = self.mission.q.copy()
        sim.robot._update_3dmodel()
        sim.carriage.T = SE3(self.mission.x, RAIL_Y, 0).A
        sim.camera.T = fk.forward_kinematics(self.mission.q, base)
        sim.env.step(0)


def main():
    from PySide6.QtWidgets import QApplication

    qt = QApplication(sys.argv)
    view, obstacles = load_world()
    simulation = None
    if "--no-swift" not in sys.argv:
        import simulation as scene

        simulation = scene.Simulation()
        simulation.launch()
        simulation.env.set_camera_pose([3.5, -5.0, 3.2], [0.0, -0.5, 1.0])
    window = gui.InspectionGUI()
    mission = Mission(view, obstacles, calibrate=True,
                    recalibrate="--recalibrate" in sys.argv)
    app = App(window, mission, simulation)
    window.show()
    exit_code = qt.exec()
    app.timer.stop()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()