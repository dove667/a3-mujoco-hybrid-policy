"""Replan a stalled source suffix using public evidence from the first grasp."""

import numpy as np
from scipy.spatial.transform import Rotation

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from retry_source_windows import ALIGNMENT_FAILURE, SourceRetryWindows
from source_x_bound import grid_group_xy
from stable90_policy import Stable90Diagnostic
from stable90_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]

PITCH_M = 0.0088333333333333
MIN_VISIBILITY = 0.75
MAX_CENTER_ERROR_M = 0.0025
MIN_WINDOW_MARGIN_M = 0.004
MAX_SAMPLE_SPREAD_M = 0.002
MIN_INITIAL_PRESENCE = 0.95
MIN_EMPTY_ATTEMPTS = 3


def infer_first_window(pose, grid, planned, samples):
    """Associate the early held center with one of five nearby nominal windows."""
    if len(samples) != 3 or len({row["measurement_id"] for row in samples}) != 3:
        return None
    if len({row["measurement_id"].rsplit(":", 1)[0] for row in samples}) != 1:
        return None
    visibility = np.array([row["visibility_gate"] for row in samples], dtype=float)
    centers_tool = np.array([row["raw_center_tool"] for row in samples], dtype=float)
    pose = np.asarray(pose, dtype=float)[:7]
    if (centers_tool.shape != (3, 3) or pose.shape != (7,)
            or not np.isfinite(centers_tool).all() or not np.isfinite(pose).all()
            or not np.isfinite(visibility).all() or min(visibility) < MIN_VISIBILITY
            or not 0.99 <= np.linalg.norm(pose[3:7]) <= 1.01):
        return None
    column = planned[0] // 20 + 1
    start = planned[0] % 20
    if planned != list(range(planned[0], planned[0] + 5)) or start > 15:
        return None
    starts = list(range(max(0, start - 2), min(15, start + 2) + 1))
    rotation = Rotation.from_quat(np.r_[pose[4:7], pose[3]])
    observed = (rotation.apply(centers_tool) + pose[:3])[:, :2]
    nominal = [grid_group_xy(grid, column, offset, 5, PITCH_M) for offset in starts]
    distances = np.linalg.norm(observed[:, None, :] - nominal, axis=-1)
    medians = np.median(distances, axis=0)
    nearest, runner_up = np.argsort(medians)[:2]
    spread = float(np.ptp(observed, axis=0).max())
    margin = float(medians[runner_up] - medians[nearest])
    if (not np.all(distances.argmin(axis=1) == nearest)
            or medians[nearest] > MAX_CENTER_ERROR_M or margin < MIN_WINDOW_MARGIN_M
            or spread > MAX_SAMPLE_SPREAD_M):
        return None
    first = (column - 1) * 20 + starts[nearest]
    return {
        "indices": list(range(first, first + 5)),
        "minimum_visibility": float(min(visibility)),
        "median_error_m": float(medians[nearest]),
        "runner_up_margin_m": margin,
        "sample_spread_m": spread,
        "measurement_ids": [row["measurement_id"] for row in samples],
    }


def replan_source_suffix(reservations, consumed, presence, completed):
    """Translate contiguous remaining packets while retaining other reservations."""
    planned_first = reservations[0]
    offset = consumed[0] - planned_first[0]
    if offset not in (1, 2) or not set(consumed).intersection(reservations[1]):
        return {}
    column = planned_first[0] // 20 + 1
    selected = {}
    fixed = set(completed) | set(consumed)
    for batch, original in enumerate(reservations[1:], start=1):
        expected_first = planned_first[0] + 5 * batch
        if original != list(range(expected_first, expected_first + 5)):
            fixed.update(original)
            continue
        indices = [index + offset for index in original]
        if any(index // 20 + 1 != column for index in indices):
            return {}
        score = float(min(presence[indices]))
        if score < MIN_INITIAL_PRESENCE:
            return {}
        selected[batch] = {"column": column, "start": indices[0] % 20,
                           "indices": indices, "confidence": score}
    if 1 not in selected or any(fixed.intersection(g["indices"]) for g in selected.values()):
        return {}
    return selected


class FirstGraspSourceRecovery(SourceRetryWindows):
    """Install a one-time source replan while preserving independent grasp checks."""

    def __init__(self, control, grid, presence, emit):
        self.grid = np.asarray(grid, dtype=float)
        self.lift = None
        self.measurements = []
        self.event_cursor = 0
        super().__init__(control, presence, emit)

    def observe_first_lift(self, actions, events):
        if self.control.batch_index != 0 or len(actions) < 2 or len(self.measurements) == 3:
            return
        previous, current = actions[-2:]
        if (self.lift is None and previous["executed_phase"] == "LIFT"
                and current["executed_phase"] == "TRANSPORT"):
            self.lift = len(actions) - 1, previous["eef_pose_public"]
        if self.lift is None:
            return
        end, _ = self.lift
        for event in events[self.event_cursor:]:
            if (event.get("event") == "reference_neural_payload_pose" and event["batch"] == 0
                    and end - 2 <= event["step"] <= end + 20):
                self.measurements.append(event)
                if len(self.measurements) == 3:
                    break
        self.event_cursor = len(events)

    def maybe_switch(self):
        control = self.control
        if (self.selected or self.lift is None or control.batch_index != 1
                or control.stage != "SELECT" or control.count != 5 or control.remaining_steps < 300
                or control._obs is None or control.current_report is not None
                or getattr(control, "_source_view_active_packet", None) is not None
                or getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(key)
                       for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))):
            return
        pads = np.asarray(control._obs["observation.force"])[12:14]
        if pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= 0.12:
            return
        reservations = [list(entry["planned_indices"]) for entry in control.batch_ledger]
        current = reservations[1]
        reports = [r for r in control.batch_reports if r.get("batch_index") == 1]
        recent = reports[-MIN_EMPTY_ATTEMPTS:]
        if (len(recent) != MIN_EMPTY_ATTEMPTS or len({r["attempt"] for r in recent}) != MIN_EMPTY_ATTEMPTS
                or any(r.get("reason") != ALIGNMENT_FAILURE or r.get("indices") != current
                       or r.get("grasp_verified") for r in recent)
                or any(r.get("release_state") == "valid" for r in reports)):
            return
        released = [r for r in control.batch_reports if r.get("batch_index") == 0]
        if (len(released) != 1 or not released[0].get("grasp_verified")
                or released[0].get("release_state") != "valid"
                or released[0].get("observed_held_count") != 5
                or released[0].get("indices") != reservations[0]):
            return
        first = infer_first_window(self.lift[1], self.grid, reservations[0], self.measurements)
        if first is None:
            return
        selected = replan_source_suffix(reservations, first["indices"], self.probability,
                                        control.completed_indices)
        if not selected:
            return
        for batch, group in selected.items():
            control.batch_ledger[batch]["planned_indices"] = list(group["indices"])
            control._source_memory.pop(batch, None)
        self.selected = selected
        control.ledger.update(state="planned", recovery_indices=[])
        control._alignment_geometry = None
        self.emit({
            "event": "replan_after_first_grasp_source_offset",
            "controller_step": control.total_steps,
            "failed_attempts": [r["attempt"] for r in recent],
            "previous_reservations": reservations,
            "published_reservations": selected,
            "inferred_first_window": first,
            "public_pads_n": pads.tolist(),
        })

    def request(self):
        self.maybe_switch()
        group = self.selected.get(self.control.batch_index)
        if group is not None:
            self.control.source_column = group["column"]
        value = self.original()
        if group is not None:
            value.update(source_column=group["column"], source_start_index=group["start"],
                         planned_indices=list(group["indices"]), requested_indices=list(group["indices"]))
        return value


class SourcePrefixAssociationDiagnostic(Stable90Diagnostic):
    def reset(self, context):
        self.restore_first_grasp_source()
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        helper = getattr(self, "first_grasp_source", None)
        if helper is not None:
            helper.observe_first_lift(self.executed_actions, self.events)
            return
        if not self.started or self.variable_branch or self.events[0]["capacity"] != 20:
            return
        control = policy_controller(self)
        if control is None or control.batch_index != 0 or list(control.batch_sizes) != [5] * 4:
            return
        target = next((row["refined"] for row in self.events
                       if row.get("event") == "initial_public_target_scene"), None)
        grid = next((row for row in self.events
                     if row.get("event") == "initial_public_neural_source_geometry"), None)
        if (target is None or target["instance_count"] != 1 or target["count_probability"] < .95
                or grid is None or grid["endpoints"] is None or grid["presence"] is None):
            return
        self.first_grasp_source = FirstGraspSourceRecovery(
            control, grid["endpoints"], grid["presence"], self.emit_neural)

    def restore_first_grasp_source(self):
        helper = getattr(self, "first_grasp_source", None)
        if helper is not None:
            helper.restore()
            self.first_grasp_source = None

    def close(self):
        self.restore_first_grasp_source()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SourcePrefixAssociationDiagnostic)
