"""Unit tests for gui.py (runs without opening a window)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

import config
import gui


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    widget = gui.InspectionGUI()
    yield widget
    widget.close()


def test_has_six_joint_and_six_velocity_sliders(window):
    assert len(window.joint_sliders) == 6
    assert len(window.twist_sliders) == 6
    np.testing.assert_allclose(window.joint_angles(), config.ROBOT.q_home,
                            atol=np.radians(0.1))


def test_joint_slider_emits_angles(window):
    received = []
    window.joints_changed.connect(received.append)
    window.joint_sliders[0].setValue(300)
    assert received[-1][0] == pytest.approx(np.radians(30))


def test_robot_update_does_not_emit(window):
    received = []
    window.joints_changed.connect(received.append)
    window.set_joint_angles([0.5, 0.1, -0.1, 0.2, 0.3, 0.4])
    assert received == []
    assert window.joint_angles()[0] == pytest.approx(0.5, abs=np.radians(0.1))


def test_velocity_slider_returns_to_zero(window):
    received = []
    window.twist_changed.connect(received.append)
    window.twist_sliders[0].setValue(100)
    assert received[-1][0] == pytest.approx(config.CONTROL.v_max_linear)
    window.twist_sliders[0].sliderReleased.emit()
    assert received[-1] == [0.0] * 6


def test_start_pause_resume(window):
    events = []
    window.start_requested.connect(lambda: events.append("start"))
    window.pause_toggled.connect(events.append)

    window.start_button.click()
    assert window.state == gui.RUNNING
    assert not window.joint_box.isEnabled()

    window.pause_button.click()
    assert window.state == gui.PAUSED
    assert window.pause_button.text() == "Resume"
    assert window.joint_box.isEnabled()

    window.pause_button.click()
    assert window.state == gui.RUNNING
    assert events == ["start", True, False]


def test_estop_latches_until_reset(window):
    stops = []
    window.estop_requested.connect(lambda: stops.append(True))
    window.start_button.click()
    window.estop_button.click()
    assert window.state == gui.ESTOPPED and stops == [True]
    assert not window.start_button.isEnabled()
    assert not window.pause_button.isEnabled()
    assert not window.twist_box.isEnabled()

    window.reset_button.click()
    assert window.state == gui.IDLE
    assert window.start_button.isEnabled()


def test_task_status(window):
    window.set_task("component")
    assert window.task_label.text() == "Task: Component"
    assert window.progress.value() == 3
    window.set_task(None)
    assert window.progress.value() == 0


def test_camera_view(window):
    image = np.zeros((480, 640, 3), np.uint8)
    image[:, :, 2] = 255  # red in BGR
    window.set_camera_image(image)
    pixmap = window.camera_label.pixmap()
    assert not pixmap.isNull()
    colour = pixmap.toImage().pixelColor(10, 10)
    assert (colour.red(), colour.blue()) == (255, 0)


def test_invalid_input_raises(window):
    with pytest.raises(ValueError):
        window.set_camera_image(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        window.set_state("FLYING")