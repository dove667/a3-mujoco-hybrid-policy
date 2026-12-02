"""Verify public camera calibration and source-relative slot sampling."""

import mujoco
import numpy as np
import pytest
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.sim.model import build_model
from source_slot_patches import SourceSlotSampler


@pytest.fixture(scope="module")
def config():
    return load_config(resource_root() / "configs/cookie_batch.yaml")


def test_analytic_front_pose_matches_nominal_cad_camera(config):
    sampler = SourceSlotSampler(config)
    model = build_model(config, scene="cookie_transfer").model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    assert np.allclose(sampler.camera_position, data.cam_xpos[cid], atol=1e-10)
    assert np.allclose(
        sampler.camera_rotation, data.cam_xmat[cid].reshape(3, 3), atol=1e-10
    )


def test_uniform_image_and_translated_source(config):
    sampler = SourceSlotSampler(config)
    layout = np.asarray(config.cookie_transfer.cookie_source_positions_m)
    columns = np.unique(layout[:, 0])
    endpoints = np.concatenate(
        [
            layout[np.isclose(layout[:, 0], x)][:5].mean(0)
            for x in [columns[0], columns[-1]]
        ]
    )
    image = np.full((256, 256, 3), 137, dtype=np.uint8)
    patches, valid, centers = sampler.sample(image, endpoints)
    assert patches.shape == (80, 16, 32, 3)
    assert np.all(valid == 1) and np.all(patches == 137)
    shifted = endpoints + [0.01, 0, 0.01, 0]
    _, _, moved_centers = sampler.sample(image, shifted)
    assert np.linalg.norm(moved_centers - centers, axis=1).min() > 0.1


def test_invalid_rgb_is_rejected(config):
    with pytest.raises(ValueError):
        SourceSlotSampler(config).sample(
            np.zeros((128, 128, 3), dtype=np.uint8), [0, 0, 0.16, 0]
        )
