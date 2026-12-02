"""Check whole source packets through the real variable admission and controller."""

import copy

import numpy as np
from test_variable_fill_gate import inputs
from variable_packet_controller import _validated_operations, nominal_target_grid
from whole_packet_operations import choose_whole_operations


def sparse_inputs():
    control, probability, prediction = inputs()
    probability[:] = 0
    probability[[27, 28, 52, 53, 54, 55, 2, 65, 66, 67]] = 1
    return control, probability, prediction


def test_small_whole_plan_fits_real_controller_and_preserves_source_inventory():
    control, probability, prediction = sparse_inputs()
    records = []
    operations, reason = choose_whole_operations(
        control, probability, prediction, records.append
    )
    assert reason == "complete_variable_plan"
    assert len(operations) == 4
    assert sorted(op["count"] for op in operations) == [1, 2, 3, 4]
    assert {i for op in operations for i in op["source"]["indices"]} == set(
        np.flatnonzero(probability)
    )
    assert len(_validated_operations(control, operations, 0)) == 4
    assert records[-1]["old_operations"] == 5
    assert records[-1]["new_operations"] == 4


def test_unknown_target_admission_stays_closed():
    control, probability, prediction = sparse_inputs()
    prediction["instances"][0]["occupied_slot_probabilities"][0] = 0.5
    operations, reason = choose_whole_operations(control, probability, prediction)
    assert operations is None
    assert reason == "target_not_confidently_empty"


def test_fixed_five_controller_admission_unchanged():
    control, _, prediction = inputs()
    operations, reason = choose_whole_operations(control, np.ones(80), prediction)
    assert operations is None
    assert reason == "complete_fixed_packet_plan_available"


def test_existing_whole_assignment_preserves_every_action_destination():
    from variable_fill_gate import choose_variable_operations

    control, probability, prediction = inputs()
    expected = choose_variable_operations(control, probability, prediction)
    actual = choose_whole_operations(control, probability, prediction)
    assert actual == expected


def test_source_probabilities_and_controller_grid_are_not_modified():
    control, probability, prediction = sparse_inputs()
    before = (
        probability.copy(),
        nominal_target_grid(control).copy(),
        copy.deepcopy(prediction),
    )
    choose_whole_operations(control, probability, prediction)
    np.testing.assert_array_equal(probability, before[0])
    np.testing.assert_array_equal(nominal_target_grid(control), before[1])
    assert prediction == before[2]
