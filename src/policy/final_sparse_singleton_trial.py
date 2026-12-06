"""Recheck uncertain sparse source packet postures from fresh RGB."""

import os

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


def verified_source_removal(report):
    """Require the controller's true Python or NumPy boolean flags."""
    flags = (
        report.get("grasp_verified"), report.get("count_verified"),
        report.get("actual_opening_reached"), report.get("bilateral_contact_cleared"),
    )
    return all(isinstance(flag, (bool, np.bool_)) and flag for flag in flags)


def source_history_confirms_remaining_four(control, operations, ids, presence):
    """Verify removal from the source without advancing the target ledger."""
    if len(ids) != 4 or presence.shape != (80,) or not np.isfinite(presence).all():
        return False
    remaining = set(ids)
    if any(presence[index] > .05 for index in range(80) if index not in remaining):
        return False
    history = {
        (row.get("batch_index"), tuple(row.get("indices") or ())): row
        for row in control.batch_reports
        if verified_source_removal(row)
    }
    consumed = set()
    for batch, operation in enumerate(operations[:-1]):
        slots = tuple(operation["source"]["indices"])
        report = history.get((batch, slots), {})
        if (not slots or consumed.intersection(slots) or remaining.intersection(slots)
                or report.get("observed_held_count") != len(slots)):
            return False
        consumed.update(slots)
    return len(consumed) == 16 and set(control.completed_indices).issubset(consumed)


def small_source_history_is_visible(control, operations, presence):
    """Check the fresh residual source census against verified gripper exits."""
    batch = control.batch_index
    remaining = {slot for op in operations[batch:] for slot in op["source"]["indices"]}
    visible = set(np.flatnonzero(presence >= .95))
    if (visible != remaining or any(presence[i] > .05 for i in range(80) if i not in remaining)):
        return False
    released = {
        (row.get("batch_index"), tuple(row.get("indices") or ()))
        for row in control.batch_reports
        if verified_source_removal(row)
        and row.get("observed_held_count") == len(row.get("indices") or ())
    }
    return all((i, tuple(op["source"]["indices"])) in released for i, op in enumerate(operations[:batch]))



class FinalSparseSingletonTrial(PlacementLedgerContinuityDiagnostic):
    posture_refresh_hook = None
    review_small_singletons = False

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None:
            return
        capacity = len(geometry.control.slots)
        if capacity == 20:
            self.install_large_posture_refresh(geometry)
        elif capacity == 10 and self.review_small_singletons:
            self.install_small_posture_refresh(geometry)

    def install_large_posture_refresh(self, geometry):
        control = geometry.control
        original = geometry.refresh
        independent_reader = None
        logged_rejection = False

        def refresh(obs, endpoints, presence, upright):
            nonlocal independent_reader, logged_rejection
            operations = control.explicit_packet_adapter.operations
            ids = list(packet_indices(control) or ())
            completed = list(set(control.completed_indices))
            if (
                control.batch_index != len(operations) - 1
                or len(ids) not in (1, 4)
                or set(ids).intersection(completed)
                or not geometry.can_refresh(obs)
                or min(presence[ids]) < geometry.presence_threshold
                or min(upright[ids]) >= geometry.upright_threshold
            ):
                return original(obs, endpoints, presence, upright)
            source_only_review = len(completed) + len(ids) != 20
            if source_only_review:
                if not source_history_confirms_remaining_four(control, operations, ids, presence):
                    return original(obs, endpoints, presence, upright)
            elif max(presence[completed]) > .05:
                return original(obs, endpoints, presence, upright)

            if independent_reader is None:
                independent_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            confidence = np.asarray(independent_reader.read(obs), dtype=float)[ids]
            reviewed = np.asarray(upright, dtype=float).copy()
            if np.isfinite(confidence).all() and np.all((confidence >= .99) & (confidence <= 1)):
                reviewed[ids] = confidence
            accepted = original(obs, endpoints, presence, reviewed)
            if accepted or not logged_rejection:
                measurements = {
                    "presence": np.asarray(presence)[ids].tolist(),
                    "conditional_upright": np.asarray(upright)[ids].tolist(),
                    "independent_upright": confidence.tolist(),
                }
                identity = {"slots": [int(i) for i in ids]}
                event = "review_final_sparse_packet_posture"
                if len(ids) == 1:
                    identity = {"slot": int(ids[0])}
                    measurements = {key: value[0] for key, value in measurements.items()}
                    event = "review_final_sparse_singleton_posture"
                self.emit_neural({
                    "event": event,
                    "batch": control.batch_index,
                    **identity,
                    **measurements,
                    "source_only_review": source_only_review,
                    "endpoints": np.asarray(endpoints).tolist(),
                    "accepted": accepted,
                })
                logged_rejection = not accepted
            return accepted

        geometry.refresh = refresh
        self.posture_refresh_hook = geometry, original, refresh

    def install_small_posture_refresh(self, geometry):
        control = geometry.control
        original = geometry.refresh
        independent_reader = None
        logged_rejection = False
        corrected_small_singleton = False

        def refresh(obs, endpoints, presence, upright):
            nonlocal independent_reader, logged_rejection, corrected_small_singleton
            adapter = control.explicit_packet_adapter
            operations = adapter.operations
            ids = list(packet_indices(control) or ())
            completed = list(set(control.completed_indices))
            continuation = corrected_small_singleton and len(ids) in (2, 3)
            expected_previous = {
                index for operation in operations[:control.batch_index]
                for index in operation["source"]["indices"]
            }
            planned = [index for operation in operations for index in operation["source"]["indices"]]
            scope_matches = (
                adapter.initial_count == 0 and 0 < control.batch_index < len(operations)
                and len(planned) == len(set(planned)) == 10
                and bool(completed)
                and (set(completed) == expected_previous or continuation)
            )
            if (
                not scope_matches or (len(ids) != 1 and not continuation)
                or set(ids).intersection(completed)
                or not geometry.can_refresh(obs)
                or min(presence[ids]) < geometry.presence_threshold
                or min(upright[ids]) >= geometry.upright_threshold
                or max(presence[completed]) > .05
            ):
                return original(obs, endpoints, presence, upright)
            if (
                min(upright[ids]) > .05
                or (continuation and not small_source_history_is_visible(control, operations, presence))
            ):
                return original(obs, endpoints, presence, upright)

            if independent_reader is None:
                independent_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            confidence = np.asarray(independent_reader.read(obs), dtype=float)[ids]
            reviewed = np.asarray(upright, dtype=float).copy()
            corrections = (np.isfinite(confidence) & (confidence >= .99) & (confidence <= 1)
                           & (reviewed[ids] < geometry.upright_threshold))
            for slot, score in zip(np.asarray(ids)[corrections], confidence[corrections], strict=True):
                reviewed[slot] = score
            accepted = original(obs, endpoints, presence, reviewed)
            if accepted and len(ids) == 1:
                corrected_small_singleton = True
            if accepted or not logged_rejection:
                single = len(ids) == 1
                self.emit_neural({
                    "event": ("review_small_sparse_followup_posture" if continuation else
                              "review_small_sparse_singleton_posture"),
                    "batch": control.batch_index,
                    **({"slot": int(ids[0])} if single else {"slots": list(map(int, ids))}),
                    "presence": float(presence[ids[0]]) if single else presence[ids].tolist(),
                    "conditional_upright": float(upright[ids[0]]) if single else upright[ids].tolist(),
                    "independent_upright": float(confidence[0]) if single else confidence.tolist(),
                    "endpoints": np.asarray(endpoints).tolist(),
                    "accepted": accepted,
                })
                logged_rejection = not accepted
            return accepted

        geometry.refresh = refresh
        self.posture_refresh_hook = geometry, original, refresh

    def restore_posture_refresh(self):
        if self.posture_refresh_hook is None:
            return
        geometry, original, refresh = self.posture_refresh_hook
        if geometry.refresh is not refresh:
            raise RuntimeError("Another component replaced the sparse posture refresh")
        geometry.refresh = original
        self.posture_refresh_hook = None

    def reset(self, context):
        self.restore_posture_refresh()
        super().reset(context)

    def close(self):
        self.restore_posture_refresh()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(FinalSparseSingletonTrial)
