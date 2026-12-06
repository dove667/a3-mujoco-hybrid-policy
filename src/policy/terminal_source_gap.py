"""Replan a released small-box batch's successor after repeated rear-gap failures."""

import json
import os

import numpy as np

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from public_target_pose import apply_target_pose
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices
from vertical_first_transport import VerticalFirstTransport


GAP_FAILURE = "fresh measured gap needs source reassociation at a reached high pose"
RETURN_RIM_MAX_AGE = 64


def choose_terminal_window(initial, fresh, upright, blocked_columns, reserved):
    """Require room behind all five pieces, in a previously untouched column."""
    if any(a.shape != (80,) or not np.isfinite(a).all() for a in (initial, fresh, upright)):
        return None
    candidates = []
    for group in confirmed_windows(np.minimum.reduce((initial, fresh, upright)), 5, .95):
        column = group["column"]
        slots = group["indices"]
        if column in blocked_columns or reserved.intersection(slots):
            continue
        behind = slice(slots[-1] + 1, slots[-1] + 3)
        if slots[-1] + 2 >= column * 20:
            continue
        if max(initial[behind]) < .05 and max(fresh[behind]) < .05:
            candidates.append(group)
    return max(candidates, key=lambda group: group["confidence"], default=None)


class SwitchedSourceTransport(VerticalFirstTransport):
    MINIMUM_RISE_M = .040

    def __init__(self, control, source_indices, emit):
        self.source_indices = tuple(source_indices)
        self.interrupted_epoch = {}
        self.resumed = set()
        super().__init__(control, emit)

    def eligible(self, report, pads):
        control = self.control
        return (
            control.batch_index == 1 and packet_indices(control) == self.source_indices
            and control.count == 5 and not control._repairing
            and report.get("grasp_verified") is True and report.get("count_verified") is True
            and report.get("observed_held_count") == 5
            and min(pads) >= .25 and max(pads) <= 2.5
        )

    def recover(self):
        if callable(getattr(self.control, "_b2_begin", None)):
            key = self.active["key"]
            if key not in self.resumed:
                self.interrupted_epoch[key] = self.control._b2_reference_epoch
            return super().recover()
        self.interrupted.add(self.active["key"])
        self.active = None
        self.control._start_source_recovery("Staged tail-packet transport lost grip or clearance", carrying=True)
        return self.control._hold(), False

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        key = control.batch_index, report.get("attempt")
        interrupted_epoch = self.interrupted_epoch.get(key)
        if (control.stage == "TRANSPORT" and interrupted_epoch is not None
                and control._b2_reference_epoch > interrupted_epoch):
            del self.interrupted_epoch[key]
            samples = control._b2_samples[-2:]
            pads = np.asarray(observation["observation.force"])[12:14]
            if (len(samples) == 2 and all(sample["count"] == control.count for sample in samples)
                    and pads.shape == (2,) and np.isfinite(pads).all() and self.eligible(report, pads)):
                self.interrupted.remove(key)
                self.resumed.add(key)
                self.emit({"event": "resume_high_transport_after_verified_slip_recheck",
                           "batch": key[0], "attempt": key[1], "count": control.count})
        return super().servo(observation, target, rotation, speed, tolerance)


class TerminalSourceGap(CombinedRecoveryPolicy):
    switched_source_transport = None
    return_rim_hook = None
    placement_audit = None

    def start(self, observation):
        self.terminal_gap_checked = set()
        self.terminal_gap_switched = False
        self.terminal_gap_upright_reader = None
        super().start(observation)
        rim = getattr(self, "rim_refresh", None)
        if rim is not None and self.terminal_gap_enabled(rim.control):
            self.install_return_rim(rim)

    def terminal_gap_enabled(self, control):
        return len(control.slots) == 10

    def install_return_rim(self, rim):
        original = rim.fit
        control = rim.control
        last_fit = None
        confirmed = None
        last_emitted = None

        def fit(observation, cameras):
            nonlocal last_fit, confirmed, last_emitted
            boxes = original(observation, cameras)
            transport = self.switched_source_transport
            report = control.current_report or {}
            key = control.batch_index, report.get("attempt")
            pads = np.asarray(observation["observation.force"])[12:14]
            if (
                transport is None or transport.control is not control or key not in transport.resumed
                or control.stage not in {"TRANSPORT", "PREPLACE_OBSERVE"}
                or pads.shape != (2,) or not np.isfinite(pads).all() or not transport.eligible(report, pads)
            ):
                last_fit = confirmed = None
                return boxes

            step = control.total_steps
            if rim.accepted_step == step and rim.pose is not None:
                pose = rim.pose
                if last_fit is not None:
                    earlier_step, earlier = last_fit
                    center_shift = np.linalg.norm(np.subtract(pose["center_xy_m"], earlier["center_xy_m"]))
                    yaw_delta = pose["yaw"] - earlier["yaw"]
                    yaw_shift = abs((yaw_delta + np.pi / 2) % np.pi - np.pi / 2)
                    if center_shift > .0015 or yaw_shift > .025:
                        confirmed = None
                    elif (control.stage == "PREPLACE_OBSERVE" and 1 <= step - earlier_step <= 8
                          and min(pose["confidence"], earlier["confidence"]) >= .8):
                        confirmed = step, pose
                last_fit = step, pose
                return boxes

            if (confirmed is None or control.stage != "TRANSPORT"
                    or control.batch_index not in getattr(control, "_d_observed", ())
                    or (boxes.get("target_box") or {}).get("anchor_confirmed")):
                return boxes
            observed, pose = confirmed
            age = step - observed
            if not 30 < age <= RETURN_RIM_MAX_AGE:
                return boxes
            updated = apply_target_pose(boxes, pose)
            target = updated["target_box"]
            target.update(anchor_confirmed=True, position_source="stable public rim observed before return",
                          position_error_m=float(pose["position_error_m"]) + .0015)
            if last_emitted != observed:
                last_emitted = observed
                self.emit_neural({"event": "reuse_stable_public_rim_on_return", "batch": key[0],
                                  "attempt": key[1], "view_age_steps": age,
                                  "center_xy_m": pose["center_xy_m"]})
            return updated

        rim.fit = fit
        self.return_rim_hook = rim, fit

    def restore_return_rim(self):
        if self.return_rim_hook is None:
            return
        rim, wrapper = self.return_rim_hook
        if rim.fit is not wrapper:
            raise RuntimeError("Another component replaced the return rim hook")
        del rim.fit
        self.return_rim_hook = None

    def maybe_refresh_source(self, observation):
        self.review_terminal_gap(observation)
        super().maybe_refresh_source(observation)

    def review_terminal_gap(self, observation):
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is None or geometry.active is not None or self.terminal_gap_switched:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        if (not self.terminal_gap_enabled(control) or adapter is None or len(adapter.operations) != 2
                or any(op["count"] != 5 for op in adapter.operations)
                or control.batch_index != 1 or control.stage != "SELECT"
                or control.remaining_steps < 480 or getattr(control, "_carrying_recovery", False)
                or getattr(control, "_source_view_active_packet", None) is not None):
            return
        ledger = control.ledger
        if any(ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices")):
            return
        current = packet_indices(control)
        if current is None or current != tuple(adapter.operation()["source"]["indices"]):
            return
        reports = [row for row in control.batch_reports if row.get("batch_index") == 1]
        recent = reports[-2:]
        if (len(recent) != 2 or recent[0]["attempt"] == recent[1]["attempt"]
                or any(tuple(row["indices"]) != current or row.get("reason") != GAP_FAILURE for row in recent)
                or any(row.get("grasp_verified") or row.get("count_verified") for row in reports)):
            return
        if not any(row.get("batch_index") == 0 and row.get("count_verified") is True
                   and row.get("release_state") == "valid" and row.get("actual_opening_reached")
                   and row.get("bilateral_contact_cleared") for row in control.batch_reports):
            return
        pads = np.asarray(observation["observation.force"])[12:14]
        wrist = np.asarray(observation["observation.eef_pose"])[:3]
        clearance = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        if (pads.shape != (2,) or wrist.shape != (3,) or not np.isfinite(np.r_[pads, wrist]).all()
                or max(pads) >= .12 or wrist[2] < clearance):
            return
        attempt = recent[-1]["attempt"]
        if attempt in self.terminal_gap_checked or len(self.terminal_gap_checked) >= 2:
            return
        self.terminal_gap_checked.add(attempt)
        fresh = np.asarray(self.occupancy_reader.read(observation))
        if not np.allclose(self.occupancy_reader.last_endpoints, geometry.endpoints, rtol=0, atol=1e-6):
            return
        if self.terminal_gap_upright_reader is None:
            self.terminal_gap_upright_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        # This model returns scores in fixed source-slot order, with no endpoint estimate.
        upright = np.asarray(self.terminal_gap_upright_reader.read(observation))
        visited = {i // 20 + 1 for row in control.batch_reports for i in row.get("indices", ())}
        visited.update(geometry.blocked_columns)
        reserved = set(control.completed_indices)
        reserved.update(i for operation in adapter.operations for i in operation["source"]["indices"])
        candidate = choose_terminal_window(geometry.presence, fresh, upright, visited, reserved)
        self.emit_neural({
            "event": "review_terminal_source_gap_replacement",
            "batch": control.batch_index, "failed_attempts": [row["attempt"] for row in recent],
            "previous_indices": list(current), "excluded_columns": sorted(visited),
            "replacement": candidate,
        })
        if candidate is None:
            return
        adapter.operation()["source"] = candidate
        retry = self.observation_retry
        if retry is not None:
            retry.helper.failed_windows.add(current)
            retry.helper.selected[control.batch_index] = candidate
            retry.reset_age()
        control.source_column = candidate["column"]
        ledger.update(planned_indices=candidate["indices"].copy(), recovery_indices=[], state="planned")
        control._source_memory.pop(control.batch_index, None)
        control._alignment_geometry = None
        control._source_reassociation_pending = None
        control._e_source_view_required = True
        self.terminal_gap_switched = True
        self.switched_source_transport = SwitchedSourceTransport(
            control, candidate["indices"], self.emit_neural,
        )
        self.install_placement_audit(control)

    def install_placement_audit(self, control):
        native = getattr(control, "_d_begin_view", None)
        if not callable(native):
            return
        recorded = 0

        def begin_view(reason):
            nonlocal recorded
            if control.batch_index == 1 and recorded < 8:
                recorded += 1
                scene = control._scene or {}
                target = scene.get("target_box") or {}
                held = scene.get("held") or {}
                event = {
                    "event": "audit_native_preplacement_view_request", "request": recorded,
                    "batch": control.batch_index, "controller_step": control.total_steps,
                    "stage": control.stage, "reason": reason,
                    "target": {key: target.get(key) for key in
                               ("center", "yaw", "confidence", "anchor_confirmed",
                                "position_source", "geometry_version")},
                    "held": {key: held.get(key) for key in ("count", "width_m", "measurement_id")},
                    "observed_batch": control.batch_index in getattr(control, "_d_observed", ()),
                    "native_path": dict(control._d_report),
                }
                serial = json.dumps(event, default=lambda value: value.tolist()
                                    if isinstance(value, (np.ndarray, np.generic)) else str(value))
                print("NATIVE_PREPLACEMENT_VIEW " + serial, flush=True)
                self.emit_neural(json.loads(serial))
            return native(reason)

        control._d_begin_view = begin_view
        self.placement_audit = control, begin_view

    def restore_placement_audit(self):
        if self.placement_audit is not None:
            control, wrapper = self.placement_audit
            if control._d_begin_view is not wrapper:
                raise RuntimeError("Another component replaced the placement audit")
            del control._d_begin_view
            self.placement_audit = None

    def restore_switched_source_transport(self):
        if self.switched_source_transport is not None:
            self.switched_source_transport.restore()
            self.switched_source_transport = None

    def reset(self, context):
        self.restore_placement_audit()
        self.restore_return_rim()
        self.restore_switched_source_transport()
        super().reset(context)

    def close(self):
        self.restore_placement_audit()
        self.restore_return_rim()
        self.restore_switched_source_transport()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalSourceGap)
