"""Move pending prefill packets away from a disturbed source column."""

import os

import numpy as np
import source_xy_policy as source_xy

from deferred_source_trial import reset_source_observation
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_xy_prior import SourceXYPrior
from sparse_first_lane_order import SparseFirstLaneOrder
from upright_grid_runtime import UprightGridReader


def choose_distinct_columns(counts, scores, blocked, reserved, threshold):
    options = []
    for count in counts:
        choices = []
        for column in range(1, 5):
            if column in blocked:
                continue
            for start in range(21 - count):
                first = (column - 1) * 20 + start
                slots = list(range(first, first + count))
                confidence = float(min(scores[slots]))
                if confidence >= threshold and reserved.isdisjoint(slots):
                    choices.append({
                        "column": column, "start": start, "indices": slots,
                        "count": count, "confidence": confidence,
                    })
        options.append(choices)
    first, second = options
    pairs = [(a, b) for a in first for b in second if a["column"] != b["column"]]

    def rank(pair):
        first, second = pair
        first_has_free_end = first["start"] == 0 or first["start"] + first["count"] == 20
        second_is_interior = 0 < second["start"] and second["start"] + second["count"] < 20
        confidence = min(first["confidence"], second["confidence"])
        return first_has_free_end, second_is_interior, confidence

    return max(pairs, key=rank, default=None)


class PrefillSourceColumns(SparseFirstLaneOrder):
    prefill_reader = None
    initial_prefill_posture = None
    reassigned_tail_slots = None
    prefill_tail_servo = None

    def start(self, observation):
        self.prefill_reader = None
        self.initial_prefill_posture = None
        self.reassigned_tail_slots = None
        super().start(observation)
        helper = self.variable_geometry_helper
        if helper is None or not helper.control.explicit_packet_adapter.initial_count:
            return
        self.prefill_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        self.initial_prefill_posture = self.prefill_reader.read(observation)
        self.install_prefill_tail_approach(helper.control)

    def install_prefill_tail_approach(self, control):
        native = control._servo
        waypoints = []
        considered = False

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            nonlocal considered
            report = control.current_report or {}
            pads = np.asarray(observation["observation.force"])[12:14]
            approaching = (
                self.reassigned_tail_slots and control.batch_index == 2 and control.stage == "APPROACH"
                and tuple(control.ledger["planned_indices"]) == self.reassigned_tail_slots
                and report.get("attempt") == 1 and np.allclose(target, control._high, atol=1e-7, rtol=0.)
                and pads.shape == (2,) and np.isfinite(pads).all() and max(pads) < .12
                and not observation.get("safety_stop")
            )
            if not approaching:
                waypoints.clear()
                return native(observation, target, rotation, speed, tolerance)
            if not considered:
                considered = True
                position, actual_rotation = control._snapshot_pose(observation)
                source_rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
                height = max(float(position[2]), float(target[2]) + .075, source_rim + .055)
                waypoints.extend([
                    (np.r_[position[:2], height], actual_rotation),
                    (np.r_[target[:2], height], np.asarray(rotation).copy()),
                ])
                self.emit_neural({
                    "event": "raise_empty_prefill_tail_approach", "batch": 2,
                    "slots": list(self.reassigned_tail_slots), "height_m": height,
                })
            if not waypoints:
                return native(observation, target, rotation, speed, tolerance)
            waypoint, orientation = waypoints[0]
            action, reached = native(observation, waypoint, orientation, min(speed, .006), tolerance)
            if reached:
                waypoints.pop(0)
                control._waypoint_reached()
            return action, False

        control._servo = servo
        self.prefill_tail_servo = control, native, servo

    def restore_prefill_tail_approach(self):
        if self.prefill_tail_servo is not None:
            control, native, servo = self.prefill_tail_servo
            if control._servo is not servo:
                raise RuntimeError("Another component replaced the prefill tail servo")
            control._servo = native
            self.prefill_tail_servo = None

    def close(self):
        self.restore_prefill_tail_approach()
        super().close()

    def reset(self, context):
        self.restore_prefill_tail_approach()
        self.prefill_reader = None
        self.initial_prefill_posture = None
        self.reassigned_tail_slots = None
        super().reset(context)

    def maybe_refresh_source(self, observation):
        if self.prefill_reader is not None:
            self.review_prefill_source(observation)
        super().maybe_refresh_source(observation)
        if self.reassigned_tail_slots:
            self.review_prefill_tail(observation)

    def review_prefill_tail(self, observation):
        helper = self.variable_geometry_helper
        control = helper.control
        slots = self.reassigned_tail_slots
        if (
            control.batch_index != 2 or control.stage != "SELECT"
            or control.current_report is not None or observation.get("safety_stop")
            or tuple(control.ledger["planned_indices"]) != slots
            or helper.last_refresh_rejection != "planned_presence_or_posture_uncertain"
            or not helper.can_refresh(observation)
        ):
            return
        completed = set(control.completed_indices)
        adapter = control.explicit_packet_adapter
        previous = {index for row in adapter.operations[:2] for index in row["source"]["indices"]}
        released = {
            row["batch_index"] for row in control.batch_reports
            if bool(row.get("count_verified")) and row.get("release_state") == "valid"
        }
        if completed != previous or not {0, 1} <= released:
            return
        motor = len(self.executed_actions)
        rejection = next((
            event for event in reversed(self.events)
            if event.get("event") == "reject_public_variable_source_refresh" and event["batch"] == 2
        ), None)
        if rejection is None or rejection["motor_index"] != motor:
            return
        presence = np.asarray(rejection["presence"], dtype=float)
        posture = np.asarray(rejection["conditional_upright"], dtype=float)
        indices = list(slots)
        if min(presence[indices]) < helper.presence_threshold or max(presence[sorted(completed)]) > .05:
            return
        fresh = self.prefill_reader.read(observation)
        if min(fresh[indices]) < helper.upright_threshold:
            return
        revised = posture.copy()
        revised[indices] = fresh[indices]
        endpoints = rejection["endpoints"]
        if helper.refresh(observation, endpoints, presence, revised):
            source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
            self.emit_neural({
                "event": "corroborate_prefill_tail_posture", "batch": 2, "slots": indices,
                "conditional_upright": posture[indices].tolist(), "independent_upright": fresh[indices].tolist(),
            })

    def review_prefill_source(self, observation):
        helper = self.variable_geometry_helper
        if helper is None or not helper.can_refresh(observation) or observation.get("safety_stop"):
            return
        control = helper.control
        adapter = control.explicit_packet_adapter
        if control.stage != "SELECT" or control.batch_index != 1 or control.current_report is not None:
            return
        complete, *remaining = adapter.operations
        if (
            len(remaining) != 2 or any(row["count"] not in (2, 3) for row in remaining)
            or any(row["source"]["column"] != complete["source"]["column"] for row in remaining)
            or any(control.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
        ):
            return
        completed = set(control.completed_indices)
        if completed != set(complete["source"]["indices"]) or not any(
            row["batch_index"] == 0 and bool(row.get("count_verified")) and row.get("release_state") == "valid"
            for row in control.batch_reports
        ):
            return

        presence = np.asarray(self.occupancy_reader.read(observation))
        conditional = np.asarray(self.conditional_reader.read(observation))
        endpoints = self.occupancy_reader.last_endpoints
        if (
            not np.allclose(endpoints, helper.endpoints, rtol=0., atol=1e-6)
            or not np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0., atol=1e-6)
            or max(presence[sorted(completed)]) > .05
        ):
            return
        current = remaining[0]["source"]["indices"]
        if min(presence[current]) < .95 or max(conditional[current]) > .20:
            return

        upright = self.prefill_reader.read(observation)
        scores = np.minimum.reduce((helper.presence, presence, self.initial_prefill_posture, upright))
        if scores.shape != (80,) or not np.isfinite(scores).all():
            return
        blocked = {complete["source"]["column"], *helper.blocked_columns}
        choices = choose_distinct_columns(
            [row["count"] for row in remaining], scores, blocked, completed, helper.upright_threshold,
        )
        if choices is None:
            return

        indices = choices[0]["indices"]
        revised = conditional.copy()
        revised[indices] = upright[indices]
        original_indices = control.ledger["planned_indices"]
        control.ledger["planned_indices"] = indices.copy()
        if not helper.refresh(observation, endpoints, presence, revised):
            control.ledger["planned_indices"] = original_indices
            return

        for batch, (row, replacement) in enumerate(zip(remaining, choices), 1):
            row["source"] = replacement
            control.batch_ledger[batch].update(
                state="planned", planned_indices=replacement["indices"].copy(), recovery_indices=[],
            )
            control._source_memory.pop(batch, None)
        control.source_column = choices[0]["column"]
        self.reassigned_tail_slots = tuple(choices[1]["indices"])
        reset_source_observation(control)
        source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
        self.emit_neural({
            "event": "renew_prefill_source_columns", "batch": 1, "previous_slots": current,
            "replacement_sources": list(choices), "original_conditional_upright": conditional[current].tolist(),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(PrefillSourceColumns)
