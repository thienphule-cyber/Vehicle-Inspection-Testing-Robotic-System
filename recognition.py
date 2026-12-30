"""Object and defect recognition with classical computer vision.

Input:  preprocessing.PreprocessResult
Output: list of Detection (overlaps are removed later in postprocessing.py)

ASSUMED: the body paint has a saturated colour (red in the simulation) and
is the dominant colour in the view.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config
import preprocessing as pp

MIN_DEFECT_AREA = 20            # pixels, ASSUMED
MAX_DEFECT_FRACTION = 0.2       # of the image area
MIN_SURROUND_PAINT = 0.7
SCRATCH_MIN_ELONGATION = 4.0
MIN_WHEEL_RADIUS = 25           # pixels
MIN_WHEEL_CIRCULARITY = 0.75


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float  # heuristic score in [0, 1], not a probability
    bbox: tuple        # (x, y, width, height) in pixels
    center: tuple      # (u, v) in pixels
    area: int          # pixels
    depth: float       # median depth in metres
    length: float      # approximate longest dimension in metres


def _make_detection(label, confidence, component, depth):
    ys, xs = np.nonzero(component)
    points = np.column_stack([xs, ys]).astype(np.float32)
    values = depth[component]
    values = values[values > 0]
    distance = float(np.median(values)) if values.size else 0.0
    (width, height) = cv2.minAreaRect(points)[1]
    return Detection(
        label=label,
        confidence=float(np.clip(confidence, 0, 1)),
        bbox=(int(xs.min()), int(ys.min()),
            int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1),
        center=(float(xs.mean()), float(ys.mean())),
        area=int(len(xs)),
        depth=distance,
        length=float((max(width, height) + 1) * distance / config.CAMERA.fx),
    )


def paint_mask(image, mask):
    """Pixels that match the dominant saturated colour of the foreground."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(int)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    coloured = mask & (saturation > 100) & (value > 60)
    if coloured.sum() < 0.2 * max(mask.sum(), 1):
        return np.zeros(mask.shape, bool)

    dominant = int(np.argmax(np.bincount(hue[coloured], minlength=180)))
    distance = np.abs(hue - dominant)
    same_hue = np.minimum(distance, 180 - distance) <= 8
    paint_value = np.median(value[coloured & same_hue])
    return mask & same_hue & (saturation > 100) & (value >= 0.75 * paint_value)


def detect_wheels(result):
    """Return (detections, mask of the areas covered by wheels)."""
    dark = ((result.labels == pp.DARK).astype(np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(dark, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0]
    detections = []
    covered = np.zeros(dark.shape, bool)

    for contour in contours:
        radius = cv2.minEnclosingCircle(contour)[1]
        if radius < MIN_WHEEL_RADIUS:
            continue
        circularity = cv2.contourArea(contour) / (np.pi * radius**2)
        if circularity < MIN_WHEEL_CIRCULARITY:
            continue
        filled = np.zeros(dark.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
        region = filled > 0
        if dark[region].mean() > 0.85:  # no visible rim in the centre
            continue
        covered |= region
        detections.append(
            _make_detection("wheel", circularity, region, result.depth))
    return detections, covered


def _classify_blob(component, result, paint_value, value, paint_hue):
    """Return (label, confidence), or None for an unknown region."""
    labels = result.labels[component]
    ys, xs = np.nonzero(component)
    points = np.column_stack([xs, ys]).astype(np.float32)
    width, height = cv2.minAreaRect(points)[1]
    elongation = (max(width, height) + 1) / (min(width, height) + 1)

    rust = np.mean(labels == pp.RUST)
    dark = np.mean(labels == pp.DARK)
    bright = np.mean(labels == pp.BRIGHT)

    if rust > 0.5:
        return "rust", rust
    if dark > 0.5:
        return "crack", dark
    if bright > 0.5 and elongation >= SCRATCH_MIN_ELONGATION:
        return "scratch", bright * min(elongation / 8 + 0.5, 1)

    # Dent: the paint colour, but noticeably darker, in a compact shape
    hull_area = cv2.contourArea(cv2.convexHull(points))
    solidity = min(len(xs) / max(hull_area, 1), 1)
    darker = 1 - np.median(value[component]) / paint_value
    hsv = cv2.cvtColor(result.image, cv2.COLOR_BGR2HSV)
    saturated = np.median(hsv[..., 1][component]) > 100
    # A dent keeps the paint hue (circular distance, since red wraps around 0)
    distance = np.abs(hsv[..., 0][component].astype(int) - paint_hue)
    same_hue = np.median(np.minimum(distance, 180 - distance)) <= 8
    if (same_hue and saturated and darker > 0.25
            and solidity > 0.8 and elongation < 3):
        return "dent", solidity * min(darker * 2, 1)
    return None


def detect_defects(result, exclude=None):
    """Find anomalies that are surrounded by body paint."""
    paint = paint_mask(result.image, result.mask)
    if not paint.any():
        return []
    value = cv2.cvtColor(result.image, cv2.COLOR_BGR2HSV)[..., 2]
    paint_value = float(np.median(value[paint]))

    candidates = result.mask & ~paint
    if exclude is not None:
        candidates &= ~exclude
    candidates = cv2.morphologyEx(candidates.astype(np.uint8),
                                cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(candidates)

    detections = []
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if not MIN_DEFECT_AREA <= area <= MAX_DEFECT_FRACTION * paint.size:
            continue
        component = components == index
        grown = cv2.dilate(component.astype(np.uint8),
                        np.ones((9, 9), np.uint8)) > 0
        ring = grown & ~component
        if not ring.any() or paint[ring].mean() < MIN_SURROUND_PAINT:
            continue
        paint_hue = int(np.argmax(np.bincount(
            cv2.cvtColor(result.image, cv2.COLOR_BGR2HSV)[..., 0][paint],
            minlength=180)))
        found = _classify_blob(component, result, paint_value, value,
                            paint_hue)
        if found and found[0] in config.VISION.defect_classes:
            detections.append(
                _make_detection(*found, component, result.depth))
    return detections


def recognize(result):
    """Detect wheels and surface defects in one preprocessed frame."""
    wheels, covered = detect_wheels(result)
    return wheels + detect_defects(result, exclude=covered)