"""Check packet separation in the public target frame, with nominal wall bounds."""

import copy
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from packet_placement_spacing import PacketPlacementSpacing, spacing_offsets


def fixture(counts=(4, 1), rows=5):
    operations = []
    start = 0
    for count in counts:
        operations.append({
            "target_column": 0, "target_rows": list(range(start, start + count)),
            "count": count, "center_local": [0, (start + (count - 1) / 2 - (rows - 1) / 2) * 0.0063333333333333, 0],
        })
        start += count
    operations += [{**op, "target_column": 1} for op in copy.deepcopy(operations)]
    return SimpleNamespace(operations=operations, initial_count=0)


def test_packets_get_spatially_ordered_offsets_without_mutating_operations():
    adapter = fixture()
    before = copy.deepcopy(adapter.operations)
    shifts = spacing_offsets(adapter, 0.029, 0.0031666666666667)
    np.testing.assert_allclose(shifts, [-0.004, 0.004, -0.004, 0.004])
    assert adapter.operations == before


def test_many_singletons_share_fixed_spread_instead_of_accumulating_gaps():
    adapter = fixture((1,) * 10, rows=10)
    shifts = spacing_offsets(adapter, 0.0448333333333333, 0.0031666666666667)
    np.testing.assert_allclose(shifts[:10], np.linspace(-0.004, 0.004, 10))
    assert np.max(np.abs(shifts)) <= 0.004


def test_single_packet_does_not_move():
    np.testing.assert_array_equal(
        spacing_offsets(fixture((5,)), 0.029, 0.0031666666666667), [0, 0]
    )


def test_prefilled_or_missing_reservations_are_rejected():
    adapter = fixture()
    adapter.initial_count = 1
    with pytest.raises(ValueError):
        spacing_offsets(adapter, 0.029, 0.0031666666666667)
    adapter = fixture()
    adapter.operations.pop()
    with pytest.raises(ValueError):
        spacing_offsets(adapter, 0.029, 0.0031666666666667)


def test_small_nominal_wall_margin_limits_the_spread():
    shifts = spacing_offsets(fixture(), 0.018, 0.0031666666666667)
    assert np.max(np.abs(shifts)) < 0.001


def test_rotated_box_shifts_pose_and_verification_in_the_same_local_frame():
    adapter = fixture()
    yaw = 0.7
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                         [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    local = np.asarray(adapter.operations[0]["center_local"])
    control = SimpleNamespace(
        explicit_packet_adapter=adapter,
        geometry=SimpleNamespace(target_bin_half_size_m=[0.063, 0.035], bin_wall_thickness_m=0.006),
        half_size=[0.025, 0.0031666666666667, 0.0185],
        batch_index=0, _target_box_reference={"yaw": yaw}, total_steps=20,
    )

    def original(scene, clearance=0):
        control._expected_local_center = local.copy()
        return np.ones(3), np.eye(3)

    control._place_pose = original
    events = []
    scope = PacketPlacementSpacing(control, events.append)
    pose, orientation = control._place_pose({}, clearance=0.01)
    np.testing.assert_allclose(pose, np.ones(3) + rotation @ [0, -0.004, 0])
    np.testing.assert_allclose(control._expected_local_center, local + [0, -0.004, 0])
    np.testing.assert_array_equal(orientation, np.eye(3))
    assert len(events) == 1
    control._place_pose({})
    assert len(events) == 1
    scope.restore()
    assert control._place_pose is original
    scope.restore()


@pytest.mark.parametrize("module_name", ["two5_inner.rule_controller", "two5_source1.legacy.rule_controller"])
def test_real_controller_updates_pose_and_expected_center(module_name):
    from a3_dual_arm_sim.config import load_config
    from a3_dual_arm_sim.contracts import EpisodeContext
    from a3_dual_arm_sim.paths import resource_root

    module = importlib.import_module("v10_leaves_17e0363838a9." + module_name)
    controller = module.RuleController(load_config(resource_root() / "configs/cookie_batch.yaml"))
    controller.reset(EpisodeContext(0, "Transfer10cookies", "cartesian_delta"))
    from test_variable_packet_controller import sparse_plan
    from variable_packet_controller import install_packet_operations

    operations = sparse_plan(controller)
    adapter = install_packet_operations(controller, operations, max_steps=6000)
    controller._held_cookie_local = np.eye(3)
    controller._held_center_local = np.zeros(3)
    scope = PacketPlacementSpacing(controller, lambda event: None)
    scene = {"target_box": {"center": [0.1, 0.1, 0.75], "yaw": 0, "confidence": 1}}
    for batch in [0, 4, 5, 9]:
        controller.batch_index = batch
        pose, _rotation = controller._place_pose(scene)
        expected = np.asarray(operations[batch]["center_local"]) + [0, scope.offsets[batch], 0]
        np.testing.assert_allclose(controller._expected_local_center, expected)
        np.testing.assert_allclose(pose, np.array([0.1, 0.1, 0.75]) + expected)
    scope.restore()
    adapter.restore()


