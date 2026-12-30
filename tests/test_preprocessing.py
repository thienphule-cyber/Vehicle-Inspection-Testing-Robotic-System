"""Unit tests for preprocessing.py using synthetic RGB-D images."""

import numpy as np
import pytest

import preprocessing as pp

RED_PAINT = (13, 13, 178)
RUST_COLOR = (18, 69, 140)


def scene():
    """Red panel 1 m away with three patches, background 5 m away."""
    image = np.full((200, 300, 3), 120, np.uint8)
    depth = np.full((200, 300), 5.0, np.float32)
    image[30:170, 40:260] = RED_PAINT
    depth[30:170, 40:260] = 1.0
    image[50:80, 60:90] = RUST_COLOR
    image[50:80, 120:150] = (5, 5, 5)
    image[50:80, 180:210] = (230, 230, 230)
    return image, depth


def test_background_is_removed():
    result = pp.preprocess(*scene())
    assert result.mask[100, 150] and not result.mask[10, 10]
    assert np.all(result.foreground[~result.mask] == 0)
    assert np.all(result.enhanced[~result.mask] == 0)


@pytest.mark.parametrize("pixel, label", [
    ((10, 10), pp.BACKGROUND),
    ((120, 150), pp.SURFACE),
    ((65, 75), pp.RUST),
    ((65, 135), pp.DARK),
    ((65, 195), pp.BRIGHT),
])
def test_pixel_classification(pixel, label):
    assert pp.preprocess(*scene()).labels[pixel] == label


def test_small_holes_are_filled_and_large_holes_remain():
    depth = np.ones((60, 60), np.float32)
    depth[10, 10] = np.nan
    depth[25:55, 25:55] = 0
    cleaned = pp.clean_depth(depth)
    assert cleaned[10, 10] == pytest.approx(1.0)
    assert cleaned[40, 40] == 0


def test_out_of_range_depth_is_invalid():
    depth = np.array([[0.1, 1.0, 10.0]] * 5, np.float32)
    cleaned = pp.clean_depth(depth)
    np.testing.assert_allclose(cleaned[2], [0.0, 1.0, 0.0])


def test_small_blobs_are_removed():
    depth = np.zeros((100, 100), np.float32)
    depth[5:9, 5:9] = 1.0
    depth[40:80, 40:80] = 1.0
    mask = pp.foreground_mask(depth)
    assert not mask[6, 6] and mask[60, 60]


def test_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    noisy = np.clip(rng.normal(120, 8, (100, 100, 3)), 0, 255).astype(np.uint8)
    assert pp.denoise(noisy).std() < noisy.std()


def test_contrast_is_enhanced():
    rng = np.random.default_rng(0)
    gray = rng.integers(100, 131, (128, 128), dtype=np.uint8)
    image = np.dstack([gray] * 3)
    assert pp.enhance_contrast(image).std() > image.std()


def test_input_is_not_modified():
    image, depth = scene()
    original_image, original_depth = image.copy(), depth.copy()
    pp.preprocess(image, depth)
    np.testing.assert_array_equal(image, original_image)
    np.testing.assert_array_equal(depth, original_depth)


def test_size_mismatch_raises():
    image, depth = scene()
    with pytest.raises(ValueError):
        pp.preprocess(image, depth[:100])


def test_wrong_image_type_raises():
    image, depth = scene()
    with pytest.raises(ValueError):
        pp.preprocess(image.astype(np.float32), depth)