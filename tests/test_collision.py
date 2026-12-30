"""Unit tests for collision.py."""

import numpy as np
import pytest

import collision

TRIANGLE = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
ZERO = np.zeros(6)


def wall_x(x):
    return {"wall": collision.rectangle(
        [(x, -3, -1), (x, 3, -1), (x, 3, 3), (x, -3, 3)])}


@pytest.mark.parametrize("p0, p1, expected", [
    ((0.2, 0.2, -1), (0.2, 0.2, 1), 0.0),     # crosses the face
    ((0.2, 0.2, 0.5), (0.3, 0.3, 0.5), 0.5),  # parallel above
    ((2, 0, -1), (2, 0, 1), 1.0),             # beside a vertex
    ((-1, 0.2, 0), (2, 0.2, 0), 0.0),         # coplanar crossing
    ((0.2, 0.2, 0.3), (0.2, 0.2, 0.3), 0.3),  # zero-length segment
])
def test_segment_triangle_distance(p0, p1, expected):
    distance = collision.segment_triangle_distance(
        np.array(p0, float), np.array(p1, float), TRIANGLE)
    assert distance == pytest.approx(expected, abs=1e-9)


def test_intersection_mask():
    hit = collision.segment_intersects_triangles(
        np.array([0.2, 0.2, -1.0]), np.array([0.2, 0.2, 1.0]), TRIANGLE)
    short = collision.segment_intersects_triangles(
        np.array([0.2, 0.2, 0.5]), np.array([0.2, 0.2, 1.0]), TRIANGLE)
    assert hit[0] and not short[0]


def test_link_chain_is_continuous():
    segments = collision.link_segments(ZERO)
    assert len(segments) == len(collision.LINK_NAMES)
    for previous, current in zip(segments[:-1], segments[1:]):
        np.testing.assert_allclose(previous[1], current[0])


def test_no_self_collision_at_zero_pose():
    assert collision.self_collisions(ZERO) == []


def test_self_collision_detected_with_large_radii():
    hits = collision.self_collisions(ZERO, radii=(1.0,) * 6)
    assert ("base", "forearm") in hits


def test_wall_through_the_arm():
    hits = collision.environment_collisions(ZERO, wall_x(1.0))
    assert ("wrist", "wall") in hits


def test_far_wall_is_safe():
    assert not collision.in_collision(ZERO, wall_x(2.0))


def test_safety_margin():
    # Camera tip is at x = 1.09 and its radius is 0.05
    assert collision.in_collision(ZERO, wall_x(1.15), margin=0.05)
    assert not collision.in_collision(ZERO, wall_x(1.15), margin=0.0)


def test_collision_between_safe_endpoints():
    path = [[-np.pi / 2, 0, 0, 0, 0, 0], [np.pi / 2, 0, 0, 0, 0, 0]]
    obstacles = wall_x(1.0)
    assert not collision.in_collision(path[0], obstacles)
    assert not collision.in_collision(path[1], obstacles)
    assert collision.first_collision_on_path(path, obstacles) == 0


def test_free_path():
    path = [ZERO, [0.3, 0, 0, 0, 0, 0]]
    assert collision.first_collision_on_path(path, wall_x(2.0)) is None