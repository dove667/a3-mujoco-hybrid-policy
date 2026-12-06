"""Test one bounded force-guided probe on a visually confirmed small sparse packet."""

import os

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller
from source_x_bound import grid_group_xy
from sparse_descend_escape_limited_policy import escape_decision, planned_presence, public_occupancy
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


def singleton_decision(control, scene, touch, occupancy, endpoints):
    if (getattr(control, "_alignment_attempt_views", 0) < 2
            or getattr(control, "_source_recovery_count", 0) < 3
            or getattr(control, "_carrying_recovery", False)
            or any(control.ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))
            or not np.isfinite(touch).all() or max(touch) >= .12):
        return None
    presence = planned_presence(control, occupancy)
    if presence is None or presence[0] < .95 or len(presence[2]) != 1:
        return None
    group = control._group(scene)
    if group is None or group.get("center") is None or endpoints is None:
        return None
    confidence = float(group.get("confidence") or 0.)
    column, row = divmod(presence[2][0], 20)
    expected = grid_group_xy(endpoints, column + 1, row, 1, .0088333333333333)
    delta = float(np.linalg.norm(np.asarray(group["center"], dtype=float)[:2] - expected))
    if not .20 <= confidence < .45 or not np.isfinite(delta) or delta > .003:
        return None
    return {"group_indices": presence[2], "group_confidence": confidence, "public_presence": presence[0],
            "singleton_center_error_m": delta}


class SparseAlignmentTrial(PlacementLedgerContinuityDiagnostic):
    posture_refresh = None

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        occupancy = public_occupancy(self.events)
        if (not self.variable_branch or control is None or len(control.slots) != 10
                or occupancy is None or not 9 <= sum(p >= .95 for p in occupancy) <= 13):
            return
        original = control._request_alignment_observation
        used = set()

        def request(obs, scene):
            batch = int(control.batch_index)
            if control.count not in (1, 2, 3, 4) or batch in used:
                return original(obs, scene)
            touch = control._touch(obs)
            if control.count == 1:
                geometry = getattr(self, "variable_geometry_helper", None)
                endpoints = getattr(geometry, "endpoints", None)
                decision = singleton_decision(control, scene, touch, occupancy, endpoints)
            else:
                decision = escape_decision(control, scene, touch, occupancy)
            if decision is None:
                return original(obs, scene)
            if control.current_report is not None:
                control.current_report.update(
                    alignment_verified=False,
                    alignment_mode="public_confirmed_force_guided_probe",
                    escape_group_confidence=decision["group_confidence"],
                    escape_public_presence=decision["public_presence"],
                )
            used.add(batch)
            self.emit_neural({
                "event": "public_confirmed_low_confidence_descend",
                "batch_index": batch, "planned_indices": decision["group_indices"],
                "group_confidence": decision["group_confidence"], "motor": control.total_steps,
                "singleton_center_error_m": decision.get("singleton_center_error_m"),
            })
            control._advance("DESCEND")

        control._request_alignment_observation = request
        self.emit_neural({"event": "enable_small_sparse_probe", "max_probes_per_batch": 1})
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None and len(control.slots) == 10:
            self.install_posture_refresh(geometry)

    def install_posture_refresh(self, geometry):
        control = geometry.control
        original = geometry.refresh
        independent_reader = None

        def refresh(obs, endpoints, presence, upright):
            nonlocal independent_reader
            operations = control.explicit_packet_adapter.operations
            ids = list(packet_indices(control) or ())
            final_pair = (
                control.batch_index == len(operations) - 1
                and len(ids) == 2
                and len(set(control.completed_indices)) == 8
                and geometry.can_refresh(obs)
            )
            if not final_pair:
                return original(obs, endpoints, presence, upright)
            if (min(presence[ids]) < geometry.presence_threshold
                    or min(upright[ids]) >= geometry.upright_threshold
                    or max(presence[control.completed_indices]) > .05):
                return original(obs, endpoints, presence, upright)
            if independent_reader is None:
                independent_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            independent = independent_reader.read(obs)[ids]
            if np.min(independent) < .99:
                return original(obs, endpoints, presence, upright)
            proposed = np.asarray(upright, dtype=float).copy()
            proposed[ids] = independent
            accepted = original(obs, endpoints, presence, proposed)
            self.emit_neural({
                "event": "review_final_sparse_pair_posture",
                "batch": control.batch_index, "indices": ids, "accepted": accepted,
                "conditional_upright": np.asarray(upright)[ids].tolist(),
                "independent_upright": independent.tolist(),
            })
            return accepted

        geometry.refresh = refresh
        self.posture_refresh = geometry, original, refresh

    def restore_posture_refresh(self):
        if self.posture_refresh is None:
            return
        geometry, original, refresh = self.posture_refresh
        if geometry.refresh is not refresh:
            raise RuntimeError("Another component replaced the sparse posture refresh")
        geometry.refresh = original
        self.posture_refresh = None

    def reset(self, context):
        self.restore_posture_refresh()
        super().reset(context)

    def close(self):
        self.restore_posture_refresh()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseAlignmentTrial)
