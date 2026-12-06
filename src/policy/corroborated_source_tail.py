"""Replan a measured-gap failure only after repeat public evidence for its tail."""

import os

import numpy as np
import source_xy_policy as source_xy

from deferred_source_trial import reset_source_observation
from dual_target_continuation import install_base_geometry_hook
from gap_window_trial import GAP_FAILURE
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from source_xy_prior import SourceXYPrior
from sparse_descend_escape_limited_policy import escape_decision
from sparse_first_lane_order import SparseFirstLaneOrder
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


MIN_VIEW_BASELINE_M = .035
MAX_EVIDENCE_AGE_STEPS = 100
MIN_SAMPLE_INTERVAL_STEPS = 16


def find_supported_tail(source, initial, presence, upright, reserved):
    base = (source["column"] - 1) * 20
    for start in range(source["start"] + 1, 14):
        slots = list(range(base + start, base + start + 5))
        beyond = slice(slots[-1] + 1, slots[-1] + 3)
        if (
            reserved.isdisjoint(slots)
            and min(initial[slots]) >= .95 and min(presence[slots]) >= .95
            and min(upright[slots]) >= .98
            and max(initial[beyond]) <= .05 and max(presence[beyond]) <= .05
        ):
            return {**source, "start": start, "indices": slots, "confidence": float(min(presence[slots]))}
    return None


class CorroboratedSourceTail(SparseFirstLaneOrder):
    tail_initial_presence = None

    def reset(self, context):
        self.tail_initial_presence = None
        super().reset(context)

    def start(self, observation):
        self.tail_initial_presence = None
        self.tail_reader = None
        self.last_tail_sample_step = -MIN_SAMPLE_INTERVAL_STEPS
        self.tail_evidence = None
        self.tail_confirmed = None
        self.tail_committed = False
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is not None:
            self.tail_initial_presence = helper.presence.copy()

    def maybe_refresh_source(self, observation):
        if self.tail_initial_presence is not None and not self.tail_committed:
            self.review_source_tail(observation)
        super().maybe_refresh_source(observation)

    def review_source_tail(self, observation):
        helper = self.variable_geometry_helper
        control = helper.control
        batch = control.batch_index
        adapter = control.explicit_packet_adapter
        if (
            len(control.slots) != 20 or control.batch_sizes != [5, 5, 5, 5]
            or adapter.initial_count or batch != 1
            or control.stage not in ("SELECT", "SOURCE_OBSERVE")
            or control.remaining_steps < 300 or helper.active is not None
            or getattr(control, "_carrying_recovery", False)
            or control.current_report is not None or observation.get("safety_stop")
            or any(control.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
        ):
            return
        slots = packet_indices(control)
        source = adapter.operation()["source"]
        if not slots or slots != tuple(source["indices"]) or source["column"] in helper.blocked_columns:
            return
        reports = [row for row in control.batch_reports if row["batch_index"] == batch]
        failures = {
            row.get("attempt") for row in reports
            if row.get("reason") == GAP_FAILURE and tuple(row.get("indices") or ()) == slots
        }
        if len(failures - {None}) < 2 or any(row.get("grasp_verified") for row in reports):
            return
        pads = np.asarray(observation["observation.force"])[12:14]
        wrist = np.asarray(observation["observation.eef_pose"])[:3]
        clearance = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        if (
            pads.shape != (2,) or wrist.shape != (3,) or not np.isfinite(np.r_[pads, wrist]).all()
            or max(pads) >= .12 or wrist[2] < clearance
        ):
            return

        if control.stage == "SOURCE_OBSERVE":
            self.observe_source_tail(observation, helper, source, slots, wrist)
            return
        confirmed = self.tail_confirmed
        if (
            confirmed is None or confirmed["original"] != slots
            or control.total_steps - confirmed["steps"][-1] > MAX_EVIDENCE_AGE_STEPS
            or control._source_view_active_packet is not None
        ):
            return
        chosen = confirmed["source"]
        adapter.operation()["source"] = chosen
        control.ledger.update(planned_indices=chosen["indices"].copy(), state="planned", recovery_indices=[])
        control._source_memory.pop(batch, None)
        reset_source_observation(control)
        self.tail_committed = True
        self.emit_neural({
            "event": "switch_large_source_to_corroborated_tail",
            "batch": batch, "previous_indices": list(slots), "selected_group": chosen,
            "evidence_steps": confirmed["steps"], "view_displacement_m": confirmed["view_displacement_m"],
        })

    def observe_source_tail(self, observation, helper, source, slots, wrist):
        control = helper.control
        step = control.total_steps
        if step - self.last_tail_sample_step < MIN_SAMPLE_INTERVAL_STEPS:
            return
        self.last_tail_sample_step = step
        presence = np.asarray(self.occupancy_reader.read(observation), dtype=float)
        if not np.allclose(self.occupancy_reader.last_endpoints, helper.endpoints, rtol=0, atol=1e-6):
            return
        if self.tail_reader is None:
            self.tail_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        upright = self.tail_reader.read(observation)
        reserved = set(control.completed_indices)
        reserved.update(
            slot for batch, operation in enumerate(control.explicit_packet_adapter.operations)
            if batch != control.batch_index for slot in operation["source"]["indices"]
        )
        candidate = find_supported_tail(source, self.tail_initial_presence, presence, upright, reserved)
        if candidate is None:
            return
        earlier = self.tail_evidence
        if (
            earlier is None or earlier["original"] != slots
            or earlier["source"]["indices"] != candidate["indices"]
            or step - earlier["step"] > MAX_EVIDENCE_AGE_STEPS
        ):
            self.tail_evidence = {"original": slots, "source": candidate, "wrist": wrist.copy(), "step": step}
            return
        displacement = float(np.linalg.norm(wrist - earlier["wrist"]))
        if displacement >= MIN_VIEW_BASELINE_M:
            self.tail_confirmed = {"original": slots, "source": candidate, "steps": [earlier["step"], step],
                                   "view_displacement_m": displacement}


class CorroboratedTailPlacement(CorroboratedSourceTail):
    """Slow the first descent beside the two packets placed before the lane change."""

    def should_limit_final_descent(self, control):
        if super().should_limit_final_descent(control):
            return True
        if not self.tail_committed or control.batch_index != 2 or control._repairing:
            return False
        operations = control.explicit_packet_adapter.operations
        target_column = operations[2]["target_column"]
        if any(row["target_column"] == target_column for row in operations[:2]):
            return False
        released = {
            row["batch_index"] for row in control.batch_reports
            if bool(row.get("count_verified")) and row.get("release_state") == "valid"
        }
        return {0, 1} <= released


class CorroboratedCrossColumnTail(CorroboratedTailPlacement):
    """Replace an uncertain final window with a corroborated tail in the same column."""

    final_alignment_request = None

    def start(self, observation):
        self.final_initial_upright = None
        self.final_tail_slots = None
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None:
            return
        control = helper.control
        adapter = control.explicit_packet_adapter
        if (
            len(control.slots) == 20 and control.batch_sizes == [5, 5, 5, 5]
            and not adapter.initial_count
            and len({row["target_column"] for row in adapter.operations}) == 2
        ):
            self.tail_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            self.final_initial_upright = self.tail_reader.read(observation)

    def maybe_refresh_source(self, observation):
        super().maybe_refresh_source(observation)
        helper = self.variable_geometry_helper
        if (
            helper is None or self.final_initial_upright is None
            or helper.last_refresh_rejection != "planned_presence_or_posture_uncertain"
        ):
            return
        control = helper.control
        adapter = control.explicit_packet_adapter
        if (
            control.batch_index != 3 or control.stage != "SELECT"
            or control.current_report is not None or observation.get("safety_stop")
            or control._source_view_active_packet is not None
            or any(control.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
            or not helper.can_refresh(observation)
        ):
            return

        motor = len(self.executed_actions)
        rejection = next((row for row in reversed(self.events)
                          if row.get("motor_index") == motor and row.get("batch") == 3
                          and row.get("event") == "reject_public_variable_source_refresh"), None)
        if rejection is None:
            return
        completed = set(control.completed_indices)
        released = {row["batch_index"] for row in control.batch_reports
                    if bool(row.get("count_verified")) and row.get("release_state") == "valid"}
        operation = adapter.operation()
        source = operation["source"]
        current = packet_indices(control)
        presence = np.asarray(rejection["presence"], dtype=float)
        if (
            len(completed) != 15 or released != {0, 1, 2}
            or current is None or current != tuple(source["indices"])
            or max(presence[sorted(completed)]) > .05
        ):
            return

        fresh = self.tail_reader.read(observation)
        standing = np.minimum(self.final_initial_upright, fresh)
        chosen = find_supported_tail(source, self.tail_initial_presence, presence, standing, completed)
        if chosen is None:
            return
        indices = chosen["indices"]
        conditional = np.asarray(rejection["conditional_upright"], dtype=float)
        original_min = float(min(conditional[list(current)]))
        replacement_min = float(min(conditional[indices]))
        if replacement_min < .60 or replacement_min - original_min < .20:
            return

        revised = conditional.copy()
        revised[indices] = fresh[indices]
        original_indices = control.ledger["planned_indices"]
        control.ledger["planned_indices"] = indices.copy()
        if not helper.refresh(observation, rejection["endpoints"], presence, revised):
            control.ledger["planned_indices"] = original_indices
            return
        operation["source"] = chosen
        self.final_tail_slots = tuple(indices)
        control.source_column = chosen["column"]
        control.ledger.update(state="planned", recovery_indices=[])
        control._source_memory.pop(3, None)
        # The new geometry already has an admitted high RGB observation.
        # Drop the old window's alignments and retain the native view requirement.
        control._alignment_geometry = None
        control._source_reassociation_pending = None
        source_xy.ACTIVE_PRIOR = SourceXYPrior(helper.endpoints, presence)
        self.install_final_alignment_probe(helper)
        self.emit_neural({
            "event": "switch_final_cross_column_source_tail", "batch": 3,
            "previous_indices": list(current), "selected_group": chosen,
            "original_conditional_upright_min": original_min,
            "replacement_conditional_upright_min": replacement_min,
            "corroborated_upright_min": float(min(standing[indices])),
        })

    def install_final_alignment_probe(self, helper):
        control = helper.control
        native = control._request_alignment_observation
        observed = set()
        used = False
        indices = self.final_tail_slots
        expected = grid_group_xy(
            helper.endpoints, indices[0] // 20 + 1, indices[0] % 20,
            len(indices), .0088333333333333,
        )

        def request(observation, scene):
            nonlocal used
            if not used and control.batch_index == 3 and packet_indices(control) == indices:
                report = control.current_report or {}
                key = report.get("attempt"), control._alignment_attempt_views
                group = control._group(scene) or {}
                center = np.asarray(group.get("center"), dtype=float)
                group_distance = (
                    float(np.linalg.norm(center[:2] - expected))
                    if center.shape == (3,) and np.isfinite(center).all() else None
                )
                observed_indices = group.get("indices")
                group_indices = () if observed_indices is None else tuple(int(i) for i in observed_indices)
                if key not in observed and len(observed) < 10:
                    observed.add(key)
                    alignment = scene.get("local_align") or {}
                    previous = np.asarray(control._selected_center, dtype=float)
                    evidence = {
                        "event": "review_final_cross_column_near_alignment", "batch": 3,
                        "attempt": key[0], "near_views": key[1],
                        "recoveries": control._source_recovery_count,
                        "carrying_recovery": bool(getattr(control, "_carrying_recovery", False)),
                        "group_indices": list(group_indices),
                        "group_confidence": float(group.get("confidence") or 0.),
                        "group_distance_m": group_distance,
                        "selected_distance_m": float(np.linalg.norm(previous[:2] - expected)) if previous.shape == (3,) else None,
                        "alignment_state": alignment.get("state"), "alignment_cache": alignment.get("cache_state"),
                        "alignment_reason": alignment.get("reason"),
                    }
                    self.emit_neural(evidence)
                pads = np.asarray(observation["observation.force"])[12:14]
                if (
                    control.current_report is not None and helper.active is None and control.remaining_steps >= 300
                    and not observation.get("safety_stop")
                    and group_indices == indices and group_distance is not None and group_distance <= .004
                    and pads.shape == (2,) and np.isfinite(pads).all()
                    and not (group.get("tilt_verified") and float(group.get("tilt_deg") or 0.) > 10.)
                ):
                    decision = escape_decision(control, scene, pads, helper.presence)
                    if decision is not None:
                        used = True
                        report.update(
                            alignment_verified=False, alignment_mode="public_confirmed_force_guided_probe",
                            escape_group_confidence=decision["group_confidence"],
                            escape_recovery_count=decision["recovery_count"],
                        )
                        self.emit_neural({
                            "event": "probe_corroborated_final_cross_column_window", "batch": 3,
                            "distance_m": group_distance, **decision,
                        })
                        control._advance("DESCEND")
                        return
            return native(observation, scene)

        control._request_alignment_observation = request
        self.final_alignment_request = control, native, request

    def restore_final_alignment_request(self):
        if self.final_alignment_request is not None:
            control, native, request = self.final_alignment_request
            if control._request_alignment_observation is not request:
                raise RuntimeError("Another component replaced the final cross-column alignment request")
            control._request_alignment_observation = native
            self.final_alignment_request = None

    def reset(self, context):
        self.restore_final_alignment_request()
        super().reset(context)

    def close(self):
        self.restore_final_alignment_request()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(CorroboratedCrossColumnTail)
