"""Accept an already reached source clearance when the higher lift waypoint stalls."""

import numpy as np

from public_controller_readout import policy_controller


class StandardLoadedLift:
    """Resume the native transfer after a verified grasp reaches a safe lift pose."""

    def act(self, observation, task=""):
        control = policy_controller(self)
        if (
            control is not None and control.stage == "LIFT" and control.batch_index > 0
            and not control._repairing and not observation.get("safety_stop")
            and list(control.batch_sizes) == [5, 5, 5, 5]
            and getattr(control, "explicit_packet_adapter", None) is None
            and control.total_steps - control._last_progress >= 20
        ):
            self.check_loaded_lift(control, observation)
        return super().act(observation, task)

    def check_loaded_lift(self, control, observation):
        report = control.current_report or {}
        if report.get("grasp_verified") is not True or report.get("count_verified") is not True:
            return
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        goal = control._high
        if not np.isfinite(np.r_[wrist, pads, goal]).all() or min(pads) < .25 or max(pads) > 3.:
            return
        offset = goal - wrist
        source_rim = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
        payload_clearance = float(np.linalg.norm(control.half_size)) + .022
        if (
            not 0. <= offset[2] <= .005 or not .003 <= np.linalg.norm(offset) <= .008
            or wrist[2] < source_rim + payload_clearance
            or not control._motion_checkpoint(observation, wrist, control._pick_rotation)
        ):
            return

        # Keep the same array identity so the native high-waypoint hook does not raise it again.
        goal[:] = wrist
        self.emit_neural({
            "event": "resume_loaded_transport_at_reached_source_clearance",
            "batch": control.batch_index, "lift_goal_offset_m": offset.tolist(),
            "wrist_above_source_rim_m": float(wrist[2] - source_rim),
        })
