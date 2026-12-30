"""Filtering of detections and selection of inspection images.

Input:  recognition.Detection objects, one list per captured image
Output: unique detections and only the images worth keeping
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config

CONTAINMENT_THRESHOLD = 0.8    # ASSUMED
DUPLICATE_IMAGE_DIFF = 3.0     # mean grey-level difference, ASSUMED


@dataclass(frozen=True)
class SelectedImage:
    index: int          # position in the input list
    image: np.ndarray
    detections: list
    score: float        # sum of detection confidences
    sharpness: float


def _intersection(a, b):
    """Overlap area of two (x, y, width, height) boxes."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0)


def iou(a, b):
    """Intersection over union of two boxes."""
    overlap = _intersection(a, b)
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union > 0 else 0.0


def containment(a, b):
    """Fraction of the smaller box that lies inside the other box."""
    smaller = min(a[2] * a[3], b[2] * b[3])
    return _intersection(a, b) / smaller if smaller > 0 else 0.0


def filter_confidence(detections,
                    threshold=config.VISION.confidence_threshold):
    return [d for d in detections if d.confidence >= threshold]


def non_max_suppression(detections,
                        iou_threshold=config.VISION.nms_iou_threshold):
    """Keep the most confident box among overlapping boxes of one class."""
    kept = []
    for candidate in sorted(detections, key=lambda d: d.confidence,
                            reverse=True):
        duplicate = any(
            candidate.label == other.label
            and (iou(candidate.bbox, other.bbox) > iou_threshold
                or containment(candidate.bbox, other.bbox)
                > CONTAINMENT_THRESHOLD)
            for other in kept)
        if not duplicate:
            kept.append(candidate)
    return kept


def process_detections(detections):
    return non_max_suppression(filter_confidence(detections))


def sharpness(image):
    """Variance of the Laplacian: higher means sharper."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _thumbnail(image):
    small = cv2.resize(image, (64, 48), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def _is_duplicate(a, b):
    """Nearly identical pictures that show the same kinds of objects."""
    if sorted(d.label for d in a.detections) != sorted(
            d.label for d in b.detections):
        return False
    difference = np.abs(_thumbnail(a.image) - _thumbnail(b.image)).mean()
    return difference < DUPLICATE_IMAGE_DIFF


def select_images(images, detections_per_image,
                max_images=config.VISION.max_images_per_view):
    """Return the best distinct images that contain valid detections."""
    if len(images) != len(detections_per_image):
        raise ValueError("images and detections must have the same length")

    candidates = []
    for index, (image, detections) in enumerate(
            zip(images, detections_per_image)):
        unique = process_detections(detections)
        if unique:
            candidates.append(SelectedImage(
                index, image, unique,
                sum(d.confidence for d in unique), sharpness(image)))

    selected = []
    for candidate in sorted(candidates,
                            key=lambda c: (c.score, c.sharpness),
                            reverse=True):
        if len(selected) >= max_images:
            break
        if not any(_is_duplicate(candidate, other) for other in selected):
            selected.append(candidate)
    return selected


def draw_detections(image, detections):
    """Return a copy of the image with boxes and labels."""
    output = image.copy()
    for d in detections:
        x, y, width, height = d.bbox
        cv2.rectangle(output, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(output, f"{d.label} {d.confidence:.2f}",
                    (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)
    return output