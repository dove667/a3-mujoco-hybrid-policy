"""Recheck the final target sweep when a source-return report triggers recovery."""

from copy import copy

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from high_gap_dense_yaw import HighGapDenseYaw
from multitarget_policy import configured
from public_controller_readout import policy_controller


TARGET_CHANNEL_RECOVERY = "target gripper channel remains infeasible after a new view"
COVERED_SEGMENTS = ("descend", "release_open", "withdraw_after_release")


class TerminalTargetChannel(HighGapDenseYaw):
    def start(self, observation):
        self.target_channel_controller = None
        super().start(observation)

    def act(self, observation, task=""):
        control = policy_controller(self)
        if (control is not None and control is not self.target_channel_controller
                and getattr(control, "batch_index", 0) > 0 and hasattr(control, "_d_macro")):
            self.install_target_channel_review(control)
        return super().act(observation, task)

    def install_target_channel_review(self, control):
        recover_source = control._start_source_recovery

        def recover(reason, carrying=False):
            if (carrying and reason == TARGET_CHANNEL_RECOVERY
                    and self.resume_verified_target_placement(control)):
                return None
            return recover_source(reason, carrying=carrying)

        control._start_source_recovery = recover
        self.target_channel_controller = control
        print(f"TARGET_CHANNEL_HOOK {type(control).__name__} batch={control.batch_index}", flush=True)

    def resume_verified_target_placement(self, control):
        packet = control.current_report or {}
        scene = control._scene or {}
        pending_goal = control._placement_goal
        left_placement = control.stage == "TRANSPORT" and pending_goal is None
        entered_placement = control.stage == "PLACE" and pending_goal is not None
        gates = {
            "final_batch": not any(control.batch_sizes[control.batch_index + 1:]),
            "placement_transition": entered_placement or left_placement,
            "source_report": control._d_report.get("domain") == "source_return",
            "fresh_goal": packet.get("target_box_frozen_step") == control.total_steps,
            "target_anchor": bool((scene.get("target_box") or {}).get("anchor_confirmed")),
            "verified_count": bool(packet.get("grasp_verified") and packet.get("count_verified")),
        }
        print(f"TARGET_CHANNEL_GATE {gates}", flush=True)
        if not all(gates.values()):
            return False

        position = np.asarray(packet.get("placement_goal_position"), dtype=float)
        rotation = np.asarray(packet.get("placement_goal_rotation"), dtype=float)
        if (position.shape != (3,) or rotation.shape != (3, 3)
                or not np.isfinite(position).all() or not np.isfinite(rotation).all()):
            return False
        if entered_placement and (
            not np.array_equal(position, pending_goal[0])
            or not np.array_equal(rotation, pending_goal[1])
        ):
            print("TARGET_CHANNEL_GOAL_MISMATCH", flush=True)
            return False

        shadow = copy(control)
        shadow._d_checker = type(control._d_checker)(control.config)
        shadow._d_protected = None
        report, data = shadow._d_macro(scene, position, rotation, .006)
        print(f"TARGET_CHANNEL_SWEEP {control._d_brief(report)}", flush=True)
        if (report is None or report["state"] != "feasible"
                or not all((report.get("coverage") or {}).get(step) for step in COVERED_SEGMENTS)):
            return False

        control._d_release_goal, protected, known = data
        control._d_protected = protected, known
        control._d_report = control._d_brief(report, domain="target_placement")
        control._placement_goal = position, rotation
        control._place_box_frozen = True
        if left_placement:
            control._advance("PLACE")
        print("TARGET_CHANNEL_RESUMED", flush=True)
        self.emit_neural({
            "event": "resume_final_placement_after_fresh_target_sweep",
            "batch": control.batch_index,
            "position_m": position.tolist(),
            "geometry_version": report.get("geometry_version"),
        })
        return True


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalTargetChannel)
