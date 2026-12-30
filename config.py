"""Central configuration for the vehicle inspection platform.

Units: metres, radians, seconds, kilograms (unless stated otherwise).
Source for robot data: ABB 3HAC035959-001, Revision AG.
Values marked ASSUMED are not from the datasheet and need tuning.
"""

from dataclasses import dataclass
from math import pi, radians


@dataclass(frozen=True)
class RobotConfig:
    name: str = "IRB 2600-12/1.65"
    dof: int = 6
    payload_kg: float = 12.0
    reach: float = 1.65                  # nominal reach
    pose_repeatability: float = 0.00004  # 0.04 mm

    # Standard DH parameters (dimensions from datasheet page 16;
    # convention and offsets follow the ir-support ABBIRB2600 model)
    d: tuple = (0.445, 0.0, 0.0, 0.795, 0.0, 0.085)
    a: tuple = (0.150, 0.700, 0.115, 0.0, 0.0, 0.0)
    alpha: tuple = (-pi / 2, 0.0, -pi / 2, pi / 2, -pi / 2, 0.0)
    theta_offset: tuple = (0.0, -pi / 2, 0.0, 0.0, 0.0, pi)

    # Joint position limits (page 64, default ranges)
    q_min: tuple = tuple(radians(v) for v in (-180, -95, -180, -400, -120, -400))
    q_max: tuple = tuple(radians(v) for v in (180, 155, 75, 400, 120, 400))

    # Joint speed limits (page 68)
    qd_max: tuple = tuple(radians(v) for v in (175, 175, 175, 360, 360, 500))

    q_home: tuple = (0.0, 0.0, 0.0, 0.0, radians(30), 0.0)  # ASSUMED


@dataclass(frozen=True)
class RailConfig:  # ASSUMED: external linear track, not part of the robot
    enabled: bool = True
    x_min: float = -2.5
    x_max: float = 2.5
    v_max: float = 0.5


@dataclass(frozen=True)
class CameraConfig:  # ASSUMED: generic virtual RGB-D camera
    width: int = 640
    height: int = 480
    fx: float = 615.0
    fy: float = 615.0
    cx: float = 320.0
    cy: float = 240.0
    depth_min: float = 0.3
    depth_max: float = 3.0
    mass_kg: float = 0.5
    # Homogeneous transform from robot flange to camera optical frame
    T_flange_camera: tuple = (
        (1.0, 0.0, 0.0, 0.00),
        (0.0, 1.0, 0.0, 0.00),
        (0.0, 0.0, 1.0, 0.06),
        (0.0, 0.0, 0.0, 1.00),
    )


@dataclass(frozen=True)
class CalibrationConfig:  # ASSUMED
    board_inner_corners: tuple = (9, 6)
    square_size: float = 0.025
    min_views: int = 15
    max_reprojection_error_px: float = 0.5


@dataclass(frozen=True)
class ControlConfig:  # ASSUMED: tune in simulation
    dt: float = 0.02
    v_max_linear: float = 0.25
    v_max_angular: float = 0.5
    # Yoshikawa manipulability thresholds
    manipulability_warning: float = 0.05
    manipulability_critical: float = 0.02
    dls_lambda_max: float = 0.1
    # PBVS
    pbvs_gain: float = 1.0
    position_tolerance: float = 0.005
    orientation_tolerance: float = radians(1.0)


@dataclass(frozen=True)
class EstimatorConfig:  # ASSUMED: EKF noise (standard deviations)
    process_std_position: float = 0.002
    process_std_orientation: float = radians(0.2)
    measurement_std_position: float = 0.01
    measurement_std_orientation: float = radians(2.0)


@dataclass(frozen=True)
class VisionConfig:  # ASSUMED
    confidence_threshold: float = 0.5
    nms_iou_threshold: float = 0.4
    max_images_per_view: int = 3
    defect_classes: tuple = ("scratch", "dent", "crack", "rust")


@dataclass(frozen=True)
class SafetyConfig:  # ASSUMED
    collision_margin: float = 0.05
    min_camera_standoff: float = 0.35


INSPECTION_TASKS = (
    "exterior",
    "undercarriage",
    "component",
    "defect_detection",
    "final_quality",
)

ROBOT = RobotConfig()
RAIL = RailConfig()
CAMERA = CameraConfig()
CALIBRATION = CalibrationConfig()
CONTROL = ControlConfig()
ESTIMATOR = EstimatorConfig()
VISION = VisionConfig()
SAFETY = SafetyConfig()