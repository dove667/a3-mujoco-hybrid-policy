"""Verify the actual rule controller caches and uses the refined placement goal."""

import copy

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from target_refinement_scope import TargetRefinementScope
from v10_leaves_17e0363838a9.two5_source1.legacy.rule_controller import RuleController
from variable_packet_controller import install_packet_operations, nominal_target_grid


def make_controller():
    control = RuleController(load_config(resource_root() / "configs/cookie_batch.yaml"))
    grid = nominal_target_grid(control)
    operation = {
        "count": 5,
        "target_index": 0,
        "target_column": 0,
        "target_rows": list(range(5)),
        "center_local": grid[0].mean(0).tolist(),
        "source": {"indices": list(range(5)), "column": 1, "start": 0},
    }
    install_packet_operations(control, [operation], max_steps=6000)
    control.stage = "TRANSPORT"
    control.total_steps = 10
    control.current_report = {}
    control._held_cookie_local = np.eye(3)
    control._group_offset = np.zeros(3)
    control._clearance = 0.04
    control._v9_preplace_observed = {0}

    def servo(observation, target, rotation, speed, *args, **kwargs):
        action = np.zeros(14)
        action[:3] = (
            target - np.asarray(observation["observation.eef_pose"][:3])
        ) / control.translation_scale
        return action, observation["test_reached"]

    control._servo = servo
    return control


def public_scene(x):
    return {
        "target_box": {
            "center": [0.1, 0.1, 0.75],
            "yaw": 0.02,
            "confidence": 0.7,
            "anchor_confirmed": False,
            "geometry_version": "target0",
            "update_rejected": {
                "candidate_center": [x, 0.1, 0.75],
                "candidate_yaw": 0.02,
            },
        }
    }


def test_real_transport_transition_keeps_action_then_uses_refined_goal():
    base, refined = make_controller(), make_controller()
    scope = TargetRefinementScope(refined, lambda event: None)
    obs = {
        "observation.eef_pose": np.r_[
            0.1, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0, 0.1, -0.25, 0.9, 1.0, 0.0, 0.0, 0.0
        ],
        "observation.state": np.zeros(16),
        "observation.force": np.zeros(18),
        "test_reached": False,
    }
    first = public_scene(0.096)
    np.testing.assert_array_equal(
        base.act(obs, copy.deepcopy(first)), refined.act(obs, copy.deepcopy(first))
    )
    base.total_steps = refined.total_steps = 14
    obs["test_reached"] = True
    second = public_scene(0.0961)
    np.testing.assert_array_equal(
        base.act(obs, copy.deepcopy(second)), refined.act(obs, copy.deepcopy(second))
    )
    assert base.stage == refined.stage == "PLACE"
    np.testing.assert_allclose(
        refined._placement_goal[0] - base._placement_goal[0],
        [-0.001975, 0, 0],
        atol=1e-12,
    )
    obs["test_reached"] = False
    before = base.act(obs, copy.deepcopy(second))
    after = refined.act(obs, copy.deepcopy(second))
    np.testing.assert_allclose(
        after[:3] - before[:3], [-0.001975 / 0.025, 0, 0], atol=1e-12
    )
    np.testing.assert_array_equal(after[3:], before[3:])
    scope.restore()
