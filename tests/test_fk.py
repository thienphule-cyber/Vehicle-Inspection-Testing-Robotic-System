"""Unit tests for fk.py."""

import numpy as np
import pytest

import config
import fk


def test_zero_pose_position_and_tool_direction():
    T = fk.forward_kinematics(np.zeros(6))
    np.testing.assert_allclose(T[:3, 3], [1.030, 0.0, 1.260], atol=1e-9)
    np.testing.assert_allclose(T[:3, 2], [1.0, 0.0, 0.0], atol=1e-9)


def test_first_joint_rotates_about_world_z():
    T = fk.forward_kinematics([np.pi / 2, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(T[:3, 3], [0.0, 1.030, 1.260], atol=1e-9)


def test_rotation_is_valid_at_home():
    R = fk.forward_kinematics(config.ROBOT.q_home)[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_link_transforms_end_at_flange():
    q = config.ROBOT.q_home
    transforms = fk.link_transforms(q)
    assert len(transforms) == config.ROBOT.dof + 1
    np.testing.assert_allclose(transforms[-1], fk.forward_kinematics(q))


def test_base_transform_is_applied():
    base = np.eye(4)
    base[:3, 3] = [0.5, -1.8, 0.2]
    T = fk.forward_kinematics(np.zeros(6), base)
    np.testing.assert_allclose(T[:3, 3], [1.530, -1.8, 1.460], atol=1e-9)


def test_camera_is_in_front_of_flange():
    T = fk.camera_pose(np.zeros(6))
    np.testing.assert_allclose(T[:3, 3], [1.090, 0.0, 1.260], atol=1e-9)


def test_matches_ir_support_model():
    module = pytest.importorskip("ir_support_extra_robots.robots")
    model = module.ABBIRB2600()
    rng = np.random.default_rng(0)
    for q in rng.uniform(config.ROBOT.q_min, config.ROBOT.q_max, size=(50, 6)):
        np.testing.assert_allclose(
            fk.forward_kinematics(q), model.fkine(q).A, atol=1e-9
        )


def test_joint_limits():
    assert fk.within_joint_limits(config.ROBOT.q_home)
    assert not fk.within_joint_limits([0, np.pi, 0, 0, 0, 0])


@pytest.mark.parametrize("bad_q", [[0.0] * 5, [np.nan] * 6])
def test_invalid_input_raises(bad_q):
    with pytest.raises(ValueError):
        fk.forward_kinematics(bad_q)