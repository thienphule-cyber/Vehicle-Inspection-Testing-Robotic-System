"""Unit tests for recognition.py using synthetic RGB-D images."""

import cv2
import numpy as np
import pytest

import preprocessing
import recognition

PAINT = (13, 13, 178)


def blank():
    image = np.full((300, 400, 3), PAINT, np.uint8)
    depth = np.ones((300, 400), np.float32)
    return image, depth


def draw(name, image):
    if name == "scratch":
        cv2.line(image, (100, 100), (220, 130), (230, 230, 230), 4)
    elif name == "crack":
        points = np.array([[100, 100], [125, 112], [140, 102], [170, 120]])
        cv2.polylines(image, [points], False, (5, 5, 5), 3)
    elif name == "rust":
        cv2.circle(image, (150, 120), 15, (18, 69, 140), -1)
    elif name == "dent":
        cv2.ellipse(image, (150, 120), (25, 18), 0, 0, 360, (5, 5, 89), -1)


def run(image, depth):
    return recognition.recognize(preprocessing.preprocess(image, depth))


@pytest.mark.parametrize("name", ["scratch", "crack", "rust", "dent"])
def test_each_defect(name):
    image, depth = blank()
    draw(name, image)
    detections = run(image, depth)
    assert [d.label for d in detections] == [name]
    detection = detections[0]
    x, y, w, h = detection.bbox
    u, v = detection.center
    assert x <= u <= x + w and y <= v <= y + h
    assert 0 < detection.confidence <= 1
    assert detection.depth == pytest.approx(1.0)


def test_clean_paint_has_no_detection():
    assert run(*blank()) == []


def test_physical_length():
    image, depth = blank()
    draw("rust", image)
    assert run(image, depth)[0].length == pytest.approx(31 / 615, rel=0.15)


def test_wheel_is_not_reported_as_defect():
    image, depth = blank()
    cv2.circle(image, (200, 150), 60, (8, 8, 8), -1)
    cv2.circle(image, (200, 150), 35, (190, 190, 190), -1)
    detections = run(image, depth)
    assert [d.label for d in detections] == ["wheel"]
    assert detections[0].center == pytest.approx((200, 150), abs=2)


def test_large_window_is_ignored():
    image, depth = blank()
    cv2.rectangle(image, (120, 80), (260, 180), (115, 89, 51), -1)
    assert run(image, depth) == []


def test_mark_on_background_is_ignored():
    image, depth = blank()
    depth[:, :] = 5.0
    draw("rust", image)
    assert run(image, depth) == []