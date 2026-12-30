"""Operator GUI for the vehicle inspection platform (view and signals only).

Run alone:  python gui.py
main.py connects the signals to the robot and calls the set_* methods.
"""

import sys
from math import degrees, radians

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPlainTextEdit, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

import config

IDLE, RUNNING, PAUSED, ESTOPPED = "IDLE", "RUNNING", "PAUSED", "E-STOP"
STATE_COLORS = {IDLE: "#607d8b", RUNNING: "#2e7d32",
                PAUSED: "#ef6c00", ESTOPPED: "#c62828"}
TWIST_NAMES = ("vx", "vy", "vz", "wx", "wy", "wz")
JOINT_SCALE = 10      # slider steps per degree
TWIST_STEPS = 100     # slider steps from zero to maximum speed


class InspectionGUI(QWidget):
    start_requested = Signal()
    estop_requested = Signal()
    reset_requested = Signal()
    pause_toggled = Signal(bool)   # True = paused
    joints_changed = Signal(list)  # six angles in radians, from the user
    twist_changed = Signal(list)   # [vx, vy, vz, wx, wy, wz]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Inspection & Testing Simulation")
        self.resize(1100, 700)
        self.state = IDLE
        self.joint_sliders, self.joint_labels = [], []
        self.twist_sliders, self.twist_labels = [], []

        controls = QVBoxLayout()
        controls.addWidget(self._build_buttons())
        controls.addWidget(self._build_joint_panel())
        controls.addWidget(self._build_twist_panel())
        controls.addStretch()

        monitor = QVBoxLayout()
        monitor.addWidget(self._build_camera_view(), stretch=3)
        monitor.addWidget(self._build_status_panel(), stretch=2)

        layout = QHBoxLayout(self)
        layout.addLayout(controls, stretch=2)
        layout.addLayout(monitor, stretch=3)

        QShortcut(QKeySequence("Esc"), self, activated=self.estop_button.click)
        self.set_joint_angles(config.ROBOT.q_home)
        self.set_state(IDLE)

    # ---- layout ------------------------------------------------------------
    def _build_buttons(self):
        box = QGroupBox("Operation")
        layout = QHBoxLayout(box)
        self.start_button = QPushButton("Start")
        self.pause_button = QPushButton("Pause")
        self.reset_button = QPushButton("Reset")
        self.estop_button = QPushButton("E-STOP (Esc)")
        self.estop_button.setStyleSheet(
            "background:#c62828; color:white; font-weight:bold; padding:8px;")
        for button in (self.start_button, self.pause_button,
                    self.reset_button, self.estop_button):
            layout.addWidget(button)
        self.start_button.clicked.connect(self._on_start)
        self.pause_button.clicked.connect(self._on_pause)
        self.reset_button.clicked.connect(self._on_reset)
        self.estop_button.clicked.connect(self._on_estop)
        return box

    def _add_slider_row(self, grid, row, name, low, high):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(low, high)
        label = QLabel()
        label.setMinimumWidth(90)
        grid.addWidget(QLabel(name), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(label, row, 2)
        return slider, label

    def _build_joint_panel(self):
        box = QGroupBox("Joint angles")
        grid = QGridLayout(box)
        r = config.ROBOT
        for i in range(r.dof):
            slider, label = self._add_slider_row(
                grid, i, f"J{i + 1}",
                round(degrees(r.q_min[i]) * JOINT_SCALE),
                round(degrees(r.q_max[i]) * JOINT_SCALE))
            slider.valueChanged.connect(self._on_joint_slider)
            self.joint_sliders.append(slider)
            self.joint_labels.append(label)
        self.joint_box = box
        return box

    def _build_twist_panel(self):
        box = QGroupBox("Cartesian velocity (hold to move)")
        grid = QGridLayout(box)
        for i, name in enumerate(TWIST_NAMES):
            slider, label = self._add_slider_row(
                grid, i, name, -TWIST_STEPS, TWIST_STEPS)
            slider.setFocusPolicy(Qt.NoFocus)  # keys cannot leave it moving
            slider.valueChanged.connect(self._on_twist_slider)
            slider.sliderReleased.connect(
                lambda s=slider: s.setValue(0))
            self.twist_sliders.append(slider)
            self.twist_labels.append(label)
        self._update_twist_labels()
        self.twist_box = box
        return box

    def _build_camera_view(self):
        box = QGroupBox("Wrist camera")
        layout = QVBoxLayout(box)
        self.camera_label = QLabel("No camera image")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(480, 360)
        self.camera_label.setStyleSheet("background:#111; color:#aaa;")
        layout.addWidget(self.camera_label)
        return box

    def _build_status_panel(self):
        box = QGroupBox("Status")
        layout = QVBoxLayout(box)
        self.state_label = QLabel()
        self.task_label = QLabel("Task: none")
        self.progress = QProgressBar()
        self.progress.setRange(0, len(config.INSPECTION_TASKS))
        self.progress.setValue(0)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        for widget in (self.state_label, self.task_label,
                    self.progress, self.log):
            layout.addWidget(widget)
        return box

    # ---- user actions ------------------------------------------------------
    def _on_start(self):
        self.set_state(RUNNING)
        self.start_requested.emit()

    def _on_pause(self):
        paused = self.state == RUNNING
        self.set_state(PAUSED if paused else RUNNING)
        self.pause_toggled.emit(paused)

    def _on_estop(self):
        self.set_state(ESTOPPED)
        self.estop_requested.emit()

    def _on_reset(self):
        self.set_task(None)
        self.set_state(IDLE)
        self.reset_requested.emit()

    def _on_joint_slider(self):
        self._update_joint_labels()
        self.joints_changed.emit(self.joint_angles())

    def _on_twist_slider(self):
        self._update_twist_labels()
        self.twist_changed.emit(self.twist())

    # ---- public interface --------------------------------------------------
    def joint_angles(self):
        return [radians(s.value() / JOINT_SCALE) for s in self.joint_sliders]

    def twist(self):
        maximum = ([config.CONTROL.v_max_linear] * 3
                   + [config.CONTROL.v_max_angular] * 3)
        return [s.value() / TWIST_STEPS * m
                for s, m in zip(self.twist_sliders, maximum)]

    def set_joint_angles(self, q):
        """Show the robot state without emitting joints_changed."""
        for slider, value in zip(self.joint_sliders, q):
            slider.blockSignals(True)
            slider.setValue(round(degrees(value) * JOINT_SCALE))
            slider.blockSignals(False)
        self._update_joint_labels()

    def set_state(self, state):
        if state not in STATE_COLORS:
            raise ValueError(f"unknown state: {state}")
        self.state = state
        self.state_label.setText(f"State: {state}")
        self.state_label.setStyleSheet(
            f"color:{STATE_COLORS[state]}; font-weight:bold;")
        self.start_button.setEnabled(state == IDLE)
        self.pause_button.setEnabled(state in (RUNNING, PAUSED))
        self.pause_button.setText("Resume" if state == PAUSED else "Pause")
        self.reset_button.setEnabled(state != RUNNING)
        for slider in self.twist_sliders:
            slider.setValue(0)
        manual = state in (IDLE, PAUSED)
        self.joint_box.setEnabled(manual)
        self.twist_box.setEnabled(manual)
        self.add_log(f"State changed to {state}")

    def set_task(self, task):
        """Show the running task, or None."""
        if task is None:
            self.task_label.setText("Task: none")
            self.progress.setValue(0)
            return
        index = config.INSPECTION_TASKS.index(task)
        self.task_label.setText(f"Task: {task.replace('_', ' ').title()}")
        self.progress.setValue(index + 1)
        self.add_log(f"Task: {task}")

    def add_log(self, message):
        self.log.appendPlainText(message)

    def set_camera_image(self, image):
        """Show a BGR uint8 image of shape (H, W, 3)."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be BGR uint8 with shape (H, W, 3)")
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        height, width = rgb.shape[:2]
        frame = QImage(rgb.data, width, height, 3 * width,
                    QImage.Format_RGB888).copy()
        self.camera_label.setPixmap(QPixmap.fromImage(frame).scaled(
            self.camera_label.size(), Qt.KeepAspectRatio,
            Qt.SmoothTransformation))

    # ---- labels ------------------------------------------------------------
    def _update_joint_labels(self):
        for slider, label in zip(self.joint_sliders, self.joint_labels):
            label.setText(f"{slider.value() / JOINT_SCALE:.1f} deg")

    def _update_twist_labels(self):
        units = ["m/s"] * 3 + ["rad/s"] * 3
        for value, label, unit in zip(self.twist(), self.twist_labels, units):
            label.setText(f"{value:+.2f} {unit}")


def main():
    app = QApplication(sys.argv)
    window = InspectionGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()