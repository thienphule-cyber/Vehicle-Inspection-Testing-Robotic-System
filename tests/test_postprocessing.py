"""Unit tests for postprocessing.py."""

import cv2
import numpy as np
import pytest

import postprocessing as post
from recognition import Detection


def detection(label="rust", confidence=0.9, bbox=(10, 10, 20, 20)):
    x, y, w, h = bbox
    return Detection(label, confidence, bbox, (x + w / 2, y + h / 2),
                     w * h, 1.0, 0.05)


def picture(level=100):
    return np.full((120, 160, 3), level, np.uint8)


def test_iou_and_containment():
    assert post.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert post.iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert post.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert post.containment((0, 0, 100, 100), (10, 10, 5, 5)) == 1.0


def test_low_confidence_is_removed():
    result = post.filter_confidence(
        [detection(confidence=0.2), detection(confidence=0.8)])
    assert [d.confidence for d in result] == [0.8]


def test_nms_keeps_the_best_box():
    result = post.non_max_suppression(
        [detection(confidence=0.6),
        detection(confidence=0.9, bbox=(11, 11, 20, 20))])
    assert [d.confidence for d in result] == [0.9]


def test_nms_removes_box_inside_another():
    result = post.non_max_suppression(
        [detection(bbox=(0, 0, 100, 100)),
        detection(confidence=0.7, bbox=(10, 10, 10, 10))])
    assert len(result) == 1


def test_nms_keeps_other_classes_and_places():
    result = post.non_max_suppression(
        [detection("rust"), detection("dent"),
        detection("rust", bbox=(80, 80, 20, 20))])
    assert len(result) == 3


def test_images_without_detections_are_dropped():
    selected = post.select_images(
        [picture(), picture()], [[], [detection(confidence=0.1)]])
    assert selected == []


def test_duplicate_images_are_selected_once():
    selected = post.select_images(
        [picture(), picture()],
        [[detection(confidence=0.7)], [detection(confidence=0.9)]])
    assert [s.index for s in selected] == [1]


def test_best_distinct_images_are_limited():
    images = [picture(level) for level in (30, 90, 150, 210)]
    found = [[detection(confidence=c)] for c in (0.6, 0.9, 0.7, 0.8)]
    selected = post.select_images(images, found, max_images=3)
    assert [s.index for s in selected] == [1, 3, 2]


def test_sharper_image_wins_a_tie():
    board = np.kron(np.indices((12, 16)).sum(axis=0) % 2, np.ones((10, 10)))
    sharp = np.dstack([(board * 255).astype(np.uint8)] * 3)
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3)
    assert post.sharpness(sharp) > post.sharpness(blurred)
    selected = post.select_images(
        [blurred, sharp], [[detection()], [detection()]], max_images=1)
    assert selected[0].index == 1


def test_drawing_does_not_modify_input():
    image = picture()
    output = post.draw_detections(image, [detection()])
    assert not np.array_equal(output, image)
    np.testing.assert_array_equal(image, picture())


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        post.select_images([picture()], [])