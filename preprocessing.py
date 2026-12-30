"""Image preprocessing for captured RGB-D frames.

Input:  colour image (BGR, uint8) and aligned depth image (metres, 0 = invalid)
Output: cleaned images, foreground mask and a class label for every pixel
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config

# Pixel classes
BACKGROUND, SURFACE, DARK, BRIGHT, RUST = range(5)

# ASSUMED thresholds in OpenCV HSV units (H 0-179, S and V 0-255)
DARK_V_MAX = 40
BRIGHT_V_MIN = 200
BRIGHT_S_MAX = 60
RUST_LOW = (6, 100, 50)
RUST_HIGH = (25, 255, 200)


@dataclass(frozen=True)
class PreprocessResult:
    image: np.ndarray       # denoised BGR image
    foreground: np.ndarray  # image with the background set to black
    enhanced: np.ndarray    # contrast-enhanced foreground
    depth: np.ndarray       # cleaned depth in metres
    mask: np.ndarray        # bool, True = foreground
    labels: np.ndarray      # uint8 pixel classes


def _check_image(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be a BGR uint8 array of shape (H, W, 3)")


def clean_depth(depth):
    """Fill small holes and remove values outside the camera range."""
    if depth.ndim != 2:
        raise ValueError("depth must be a 2D array")
    cleaned = np.nan_to_num(depth.astype(np.float32), nan=0.0,
                            posinf=0.0, neginf=0.0)
    cleaned[cleaned < 0] = 0

    holes = cleaned == 0
    cleaned[holes] = cv2.medianBlur(cleaned, 5)[holes]

    c = config.CAMERA
    cleaned[(cleaned < c.depth_min) | (cleaned > c.depth_max)] = 0
    return cleaned


def denoise(image):
    """Edge-preserving smoothing, so that thin cracks are not blurred away."""
    return cv2.bilateralFilter(image, d=5, sigmaColor=30, sigmaSpace=5)


def enhance_contrast(image):
    """CLAHE on the lightness channel only, keeping the colours."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def foreground_mask(depth, max_depth=config.CAMERA.depth_max, min_area=200):
    """Remove the background using depth, then drop small isolated blobs."""
    mask = ((depth > 0) & (depth <= max_depth)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(components, keep)


def classify_pixels(image, mask):
    """Label every pixel by colour. Pixels outside the mask are background."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]

    labels = np.full(mask.shape, SURFACE, np.uint8)
    labels[cv2.inRange(hsv, RUST_LOW, RUST_HIGH) > 0] = RUST
    labels[value < DARK_V_MAX] = DARK
    labels[(value > BRIGHT_V_MIN) & (saturation < BRIGHT_S_MAX)] = BRIGHT
    labels[~mask] = BACKGROUND
    return labels


def preprocess(image, depth, max_depth=config.CAMERA.depth_max):
    """Run the full preprocessing pipeline on one RGB-D frame."""
    _check_image(image)
    if image.shape[:2] != depth.shape:
        raise ValueError("image and depth must have the same size")

    cleaned = clean_depth(depth)
    smooth = denoise(image)
    mask = foreground_mask(cleaned, max_depth)
    foreground = np.where(mask[:, :, None], smooth, 0).astype(np.uint8)
    enhanced = np.where(mask[:, :, None], enhance_contrast(smooth), 0)

    return PreprocessResult(
        image=smooth,
        foreground=foreground,
        enhanced=enhanced.astype(np.uint8),
        depth=cleaned,
        mask=mask,
        labels=classify_pixels(smooth, mask),
    )