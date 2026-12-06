"""Prefer a corroborated unused window before executing a terminal straightening route."""

import os

import numpy as np

from deferred_source_trial import reset_source_observation
from dual_target_continuation import install_base_geometry_hook
from final_sparse_singleton_trial import verified_source_removal
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from public_controller_readout import policy_controller
from source_observation_trial import ObservationOnlySourceWindows
from sparse_first_lane_order import SparseFirstLaneOrder
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


def choose_upright_window(initial, upright_initial, presence, posture, unavailable, recent_source=()):
    candidates = []
    preferred_column, preferred_start = (divmod(recent_source[0], 20) if recent_source else (-1, 0))
    for window in confirmed_windows(initial, 5, .95):
        slots = window["indices"]
        if unavailable.intersection(slots) or min(presence[slots]) < .95 or min(upright_initial[slots]) < .95:
            continue
        scores = np.sort(posture[slots])
        if scores[0] < .12 or scores[1] < .78:
            continue
        preferred = window["column"] == preferred_column + 1 and scores[0] >= .90
        distance = abs(window["start"] - preferred_start) if preferred else 0
        priority = preferred, -distance, float(scores[1]), float(min(upright_initial[slots]))
        candidates.append((priority, window))
    return max(candidates, key=lambda item: item[0], default=None)


class TiltedTerminalWindow(SparseFirstLaneOrder):
    terminal_initial_upright = None
    terminal_window_committed = False

    def reset(self, context):
        self.terminal_initial_upright = None
        self.terminal_window_committed = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        if (
            control is not None and not self.variable_branch and len(control.slots) == 20
            and list(control.batch_sizes) == [5, 5, 5, 5]
        ):
            self.terminal_initial_upright = UprightGridReader(
                os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"],
            ).read(observation)

    def act(self, observation, task=""):
        if not self.terminal_window_committed:
            self.reconsider_terminal_straightening(observation)
        return super().act(observation, task)

    def reconsider_terminal_straightening(self, observation):
        control = policy_controller(self)
        if (control is None or control.stage != "PUSH_APPROACH" or control.phase_steps > 1
                or control.batch_index != 3):
            return
        readiness = {
            "initial_upright": self.terminal_initial_upright is not None,
            "remaining_steps": control.remaining_steps,
            "carrying_recovery": bool(getattr(control, "_carrying_recovery", False)),
            "safety_stop": bool(observation.get("safety_stop")),
            "alignment_endpoints": None if self.alignment_endpoints is None else np.asarray(self.alignment_endpoints).tolist(),
            "current_report": bool(control.current_report),
            "ledger": {field: list(control.ledger.get(field) or ()) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            )},
        }
        if (
            not readiness["initial_upright"] or control.remaining_steps < 420
            or readiness["safety_stop"]
            or self.alignment_endpoints is None or not control.current_report
            or any(readiness["ledger"].values())
        ):
            self.emit_neural({"event": "review_tilted_terminal_window", "batch": 3, **readiness})
            return
        released = {
            row["batch_index"]: tuple(row.get("indices") or ()) for row in control.batch_reports
            if row["batch_index"] < 3 and verified_source_removal(row)
            and row.get("release_state") == "valid" and row.get("observed_held_count") == 5
            and len(row.get("indices") or ()) == 5
        }
        removed_slots = {slot for slots in released.values() for slot in slots}
        current = packet_indices(control)
        if not current or len(removed_slots) != 15 or set(released) != {0, 1, 2}:
            self.emit_neural({
                "event": "review_tilted_terminal_window", "batch": 3, **readiness,
                "source_removals": released, "current_packet": current,
            })
            return

        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        held = (getattr(control, "_scene", None) or {}).get("held") or {}
        if (
            pads.shape != (2,) or wrist.shape != (3,) or not np.isfinite(np.r_[pads, wrist]).all()
            or max(pads) >= .12 or wrist[2] < rim + .014
            or bool(held.get("currently_held")) or bool(held.get("following"))
        ):
            self.emit_neural({
                "event": "review_tilted_terminal_window", "batch": 3, **readiness,
                "pads_n": pads.tolist(), "wrist_z_m": float(wrist[2]), "minimum_wrist_z_m": rim + .014,
            })
            return

        initial = np.asarray(next(
            row["probability"] for row in self.events if row.get("event") == "initial_rgb_source_occupancy"
        ))
        presence, posture = self.read_source_evidence(observation)
        unavailable = removed_slots | set(control.completed_indices) | set(current)
        recent_source = ()
        if 2 in getattr(self, "recovered_standard_source_batches", ()):
            recent_source = released[2]
        choice = choose_upright_window(initial, self.terminal_initial_upright, presence, posture, unavailable,
                                       recent_source=recent_source)
        planned_minimum = float(min(posture[list(current)]))
        self.emit_neural({
            "event": "review_tilted_terminal_window", "batch": 3, **readiness,
            "source_removals": released, "current_packet": current, "planned_conditional_minimum": planned_minimum,
            "selected_group": None if choice is None else choice[1],
        })
        if planned_minimum >= .20 or choice is None:
            return
        priority, selected = choice
        retry = self.observation_retry
        if retry is not None and retry.control is control:
            helper = retry.helper
        else:
            if self.alignment_windows is None:
                self.alignment_windows = ObservationOnlySourceWindows(control, initial, self.emit_neural)
            helper = self.alignment_windows

        report = control.current_report
        report.update(outcome="recovery_needed", reason="replaced before starting the straightening path")
        control.batch_reports.append(report.copy())
        control.current_report = control._report = None
        helper.selected[3] = selected
        control.ledger.update(planned_indices=list(selected["indices"]), state="planned", recovery_indices=[])
        control._source_memory.pop(3, None)
        control.source_column = selected["column"]
        # _commit can retain the prior carry-recovery flag after a verified release.
        # Source-removal reports, an empty ledger and live force checks establish an empty gripper.
        control._carrying_recovery = False
        reset_source_observation(control)
        control._advance("SELECT")
        self.terminal_window_committed = True
        self.emit_neural({
            "event": "replace_tilted_terminal_source_before_straightening",
            "batch": 3, "previous_slots": list(current), "selected_group": selected,
            "prior_source_removal_batches": sorted(released),
            "reuses_recovered_source_column": bool(priority[0]),
            "cleared_prior_carry_recovery": readiness["carrying_recovery"],
            "initial_upright": self.terminal_initial_upright[selected["indices"]].tolist(),
            "fresh_conditional_upright": posture[selected["indices"]].tolist(),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(TiltedTerminalWindow)
