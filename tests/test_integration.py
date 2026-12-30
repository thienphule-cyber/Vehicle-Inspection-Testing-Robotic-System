"""Integration tests covering all modules of the platform."""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

import camera
import collision
import config
import estimator
import get_stl
import gui
import main
import simulation

PAINT = (0.70, 0.05, 0.05, 1.0)
RUST = (0.55, 0.27, 0.07, 1.0)
PLAN = {"exterior": [((0.0, -1.55, 1.77), (0.0, -0.9, 1.77))]}


def panel(y, x0, x1, z0, z1):
    return collision.rectangle(
        [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)])


def make_mission(tmp_path, defect):
    wall = panel(-0.90, -1.0, 1.0, 1.0, 2.5)
    meshes = [(wall, PAINT)]
    if defect:
        meshes.append((panel(-0.902, -0.035, 0.035, 1.735, 1.805), RUST))
    return main.Mission(camera.VirtualCamera(meshes), {"wall": wall},
                        plan=PLAN, log=lambda text: None,
                        results_dir=tmp_path)


@pytest.fixture(scope="module")
def stl_dir(tmp_path_factory):
    """Generate all STL files in a temporary folder."""
    folder = tmp_path_factory.mktemp("stl")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(get_stl, "OUTPUT_DIR", folder)
        patch.setattr(simulation, "OUTPUT_DIR", folder)
        get_stl.main()
        yield folder


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def test_camera_depth_and_colour():
    view = camera.VirtualCamera([(panel(-0.9, -1, 1, 1, 2.5), PAINT)])
    T = estimator.look_at(np.array([0.0, -1.9, 1.75]), [0.0, -0.9, 1.75])
    image, depth = view.render(T)
    assert depth[240, 320] == pytest.approx(1.0, abs=1e-4)
    assert image[240, 320, 2] > 150 and image[240, 320, 0] < 30


def test_all_stl_files_are_generated(stl_dir):
    for name in get_stl.COLORS:
        assert (stl_dir / f"{name}.stl").stat().st_size > 0


def test_calibration_in_the_real_layout(stl_dir, tmp_path):
    view, obstacles = main.load_world()
    mission = main.Mission(view, obstacles, log=lambda text: None,
                        results_dir=tmp_path)
    for _ in mission.run_calibration():
        pass

    nominal = np.array(config.CAMERA.T_flange_camera)
    np.testing.assert_allclose(mission.K, estimator.default_intrinsics(),
                            atol=8.0)
    np.testing.assert_allclose(mission.T_flange_camera[:3, 3],
                            nominal[:3, 3], atol=0.01)
    assert mission.calibration_rms < 0.5
    np.testing.assert_allclose(mission.q, main.STOW, atol=1e-9)
    assert (tmp_path / "calibration.json").exists()


def test_saved_calibration_is_loaded(tmp_path):
    main.calibration.save_calibration(
        tmp_path / "calibration.json", K=np.eye(3), X=np.eye(4), rms=0.1)
    mission = make_mission(tmp_path, defect=False)
    assert list(mission.run_calibration()) == []
    np.testing.assert_allclose(mission.K, np.eye(3))
    assert mission.calibration_rms == pytest.approx(0.1)


def test_process_finds_the_defect(tmp_path):
    mission = make_mission(tmp_path, defect=True)
    for _ in mission.run():
        assert mission.is_safe(mission.q)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["verdict"] == "FAIL"
    assert [d["type"] for d in report["defects"]] == ["rust"]
    np.testing.assert_allclose(
        report["defects"][0]["position_m"], [0.0, -0.902, 1.77], atol=0.03)


def test_clean_panel_passes(tmp_path):
    mission = make_mission(tmp_path, defect=False)
    for _ in mission.run():
        pass
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["verdict"] == "PASS"


def test_start_button_runs_and_estop_stops(qt, tmp_path):
    window = gui.InspectionGUI()
    app = main.App(window, make_mission(tmp_path, defect=True))
    app.timer.stop()  # ticks are driven by the test

    window.start_button.click()
    for _ in range(20):
        app.tick()
    assert window.state == gui.RUNNING and app.process is not None

    window.estop_button.click()
    q = app.mission.q.copy()
    app.tick()
    assert app.process is None
    np.testing.assert_allclose(app.mission.q, q)
    window.close()


def test_manual_velocity_control(qt, tmp_path):
    window = gui.InspectionGUI()
    app = main.App(window, make_mission(tmp_path, defect=False))
    app.timer.stop()
    q = app.mission.q.copy()
    window.twist_sliders[2].setValue(50)  # move up
    app.tick()
    assert not np.allclose(app.mission.q, q)
    window.close()


def test_swift_scene_follows_the_mission(qt, stl_dir, tmp_path):
    scene = simulation.Simulation()
    scene.launch(headless=True)
    window = gui.InspectionGUI()
    app = main.App(window, make_mission(tmp_path, defect=False), scene)
    app.timer.stop()
    app.mission.x = 0.5
    app.refresh()
    assert scene.carriage.T[0, 3] == pytest.approx(0.5)
    window.close()