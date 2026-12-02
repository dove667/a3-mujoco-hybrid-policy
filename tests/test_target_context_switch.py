"""Invalidate only target-specific near-view state when routing changes boxes."""

import importlib
from types import SimpleNamespace
import pytest


def helper():
    return importlib.import_module("target_context_switch").switch_target_context


def test_changed_target_drops_previous_metric_fitter_and_preserves_robot_and_source_state():
    metric = object()
    source = object()
    controller = object()
    transfer = SimpleNamespace(
        _inner_metric_target=metric, vision=source, controller=controller
    )
    assert helper()(transfer, previous=1, current=0)
    assert transfer._inner_metric_target is None
    assert transfer.vision is source and transfer.controller is controller


def test_same_target_preserves_current_measurement():
    metric = object()
    transfer = SimpleNamespace(_inner_metric_target=metric)
    assert not helper()(transfer, previous=1, current=1)
    assert transfer._inner_metric_target is metric


@pytest.mark.parametrize(
    "transfer", [None, SimpleNamespace(), SimpleNamespace(_inner_metric_target=None)]
)
def test_missing_optional_near_view_state_is_safe(transfer):
    assert not helper()(transfer, previous=0, current=1)


def test_one_target_scene_does_not_discard_its_observer():
    metric = object()
    transfer = SimpleNamespace(_inner_metric_target=metric)
    assert not helper()(transfer, previous=None, current=None)
    assert transfer._inner_metric_target is metric
