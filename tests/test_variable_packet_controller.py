"""Exercise explicit variable packet requests and poses on real legacy controllers."""

import copy
import importlib

import numpy as np
import pytest
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.contracts import EpisodeContext
from a3_dual_arm_sim.paths import resource_root
from variable_target_fill_plan import plan_fill_operations


@pytest.fixture(
    params=["two5_inner.rule_controller", "two5_source1.legacy.rule_controller"]
)
def controller(request):
    module = importlib.import_module("v10_leaves_17e0363838a9." + request.param)
    control = module.RuleController(
        load_config(resource_root() / "configs/cookie_batch.yaml")
    )
    control.reset(
        EpisodeContext(0, "Transfer 10 cookies into the box", "cartesian_delta")
    )
    return control


def sparse_plan(control, occupied=()):
    from variable_packet_controller import nominal_target_grid

    occupancy = np.zeros((2, 5))
    for column, row in occupied:
        occupancy[column, row] = 1
    target = {"occupancy": occupancy, "centers_local": nominal_target_grid(control)}
    source = np.zeros(80)
    source[:20:2] = 1
    return plan_fill_operations(source, [target])["operations"]


def test_real_controller_requests_all_ten_singletons_and_correct_columns(controller):
    from variable_packet_controller import install_packet_operations

    operations = sparse_plan(controller)
    adapter = install_packet_operations(controller, operations, max_steps=6000)
    for batch, op in enumerate(operations):
        controller.batch_index = batch
        request = controller.perception_request()
        assert request["count"] == 1
        assert request["planned_indices"] == op["source"]["indices"]
        assert request["source_column"] == op["source"]["column"]
        assert request["source_start_index"] == op["source"]["start"]
        assert request["target_column"] == op["target_column"]
        assert request["expected_target_count"] == batch + 1
        assert request["target_rows"] == op["target_rows"]
    assert controller.max_steps == 6000
    adapter.restore()


def test_pose_tracks_explicit_slot_with_rotated_box_and_held_offset(controller):
    from variable_packet_controller import install_packet_operations

    operations = sparse_plan(controller)
    adapter = install_packet_operations(controller, operations, max_steps=6000)
    yaw = 0.73
    rotation = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    center = np.array([0.3, -0.1, 0.75])
    controller._held_cookie_local = np.eye(3)
    controller._held_center_local = np.array([0.01, -0.004, 0.003])
    for batch, operation in enumerate(operations):
        controller.batch_index = batch
        local = np.asarray(operation["center_local"])
        position, orientation = controller._place_pose(
            {"target_box": {"center": center, "yaw": yaw, "confidence": 1}},
            clearance=0.02,
        )
        np.testing.assert_allclose(
            position + orientation @ controller._held_center_local,
            center + rotation @ (local + [0, 0, 0.02]),
        )
        np.testing.assert_allclose(controller._expected_local_center, local)
    adapter.restore()


def test_prefill_is_included_in_visual_count_verification(controller):
    from variable_packet_controller import install_packet_operations

    operations = sparse_plan(controller, occupied=((0, 0), (1, 0)))
    adapter = install_packet_operations(
        controller, operations, max_steps=6000, initial_occupied_count=2
    )
    controller.batch_index = 0
    assert controller.perception_request()["expected_target_count"] == 3
    placement = {"state": "valid", "confidence": 1, "count_confidence": 1, "count": 3}
    assert controller._placement_state({"placement": placement})[0] == "valid"
    assert (
        controller._placement_state({"placement": {**placement, "count": 1}})[0]
        == "invalid"
    )
    assert (
        controller._placement_state(
            {"placement": {**placement, "count": 1, "count_scope": "batch"}}
        )[0]
        == "valid"
    )
    adapter.restore()


def test_duplicate_source_or_target_reservations_are_rejected(controller):
    from variable_packet_controller import install_packet_operations

    operations = sparse_plan(controller)
    bad = copy.deepcopy(operations)
    bad[1]["source"] = copy.deepcopy(bad[0]["source"])
    with pytest.raises(ValueError):
        install_packet_operations(controller, bad, max_steps=6000)
    bad = copy.deepcopy(operations)
    bad[1]["target_column"] = bad[0]["target_column"]
    bad[1]["target_rows"] = bad[0]["target_rows"]
    bad[1]["center_local"] = bad[0]["center_local"]
    with pytest.raises(ValueError):
        install_packet_operations(controller, bad, max_steps=6000)
