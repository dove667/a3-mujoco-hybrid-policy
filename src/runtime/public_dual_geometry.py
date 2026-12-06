"""Omit the legacy source-adjacency placement decorator during a qualified start."""

from evaluate_two5_adjacent_window_lane_clearance import AdjacentWindowLaneClearance
from evaluate_two5_first_window_target_anchor import FirstWindowTargetAnchor


def scope_nominal_dual_start(active, eligible, emit):
    """Select the parent constructor once; each native actor owns its process."""
    if (
        not isinstance(active, AdjacentWindowLaneClearance)
        or getattr(active, "transfer", None) is not None
        or getattr(active, "_nominal_dual_start_wrapped", False)
    ):
        return False
    original = active.start_transfer
    legacy = AdjacentWindowLaneClearance.start_transfer

    def start_transfer():
        applied = bool(eligible())
        if not applied:
            result = original()
        else:
            if AdjacentWindowLaneClearance.start_transfer is not legacy:
                raise ValueError(
                    "Unexpected concurrent source constructor modification"
                )
            # Keep the source grasp, first-target estimator and reachable approach.
            # The omitted decorator ties placement offsets to source adjacency.
            AdjacentWindowLaneClearance.start_transfer = (
                FirstWindowTargetAnchor.start_transfer
            )
            try:
                result = original()
            finally:
                AdjacentWindowLaneClearance.start_transfer = legacy
        emit(
            {
                "event": "scope_public_dual_column_geometry",
                "applied": applied,
                "controller_step": active.transfer.controller.total_steps,
                "input_contract": "Public two-target schedule and four disjoint source windows",
                "source_class_restored": AdjacentWindowLaneClearance.start_transfer
                is legacy,
            }
        )
        return result

    active.start_transfer = start_transfer
    active._nominal_dual_start_wrapped = True
    return True
