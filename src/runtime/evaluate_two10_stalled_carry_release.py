"""Try a staged set-down when a firmly held load stalls above its target row."""

import numpy as np
from evaluate_two10_early_contact_retreat import EarlyContactRetreat, EarlyContactRetreatHybrid


class StalledCarryRelease(EarlyContactRetreat):
    def __init__(self, context):
        super().__init__(context)
        self.approach = None
        self.stalled_release_batches = set()
        self.recover_after_stall = self.controller._start_source_recovery
        self.servo_after_stall = self.controller._servo
        self.controller._start_source_recovery = self.set_down_after_stall
        self.controller._servo = self.staged_release_servo

    def set_down_after_stall(self, reason, carrying=False):
        control = self.controller
        batch = control.batch_index
        if (
            reason != "transport stopped making pose progress" or not carrying
            or control.stage != "TRANSPORT" or control._repairing or batch in self.stalled_release_batches
        ):
            self.approach = None
            return self.recover_after_stall(reason, carrying)

        history = self.grip_history
        if (
            len(history) < 4
            or not all(index == batch and 1.1 <= min(pads) <= max(pads) <= 1.85
                       and abs(pads[0] - pads[1]) <= 0.24 for index, _, pads in history)
            or np.ptp([opening for _, opening, _ in history]) > 0.0015
        ):
            return self.recover_after_stall(reason, carrying)

        position, rotation = control._snapshot_pose(control._obs)
        scene = control._scene
        held = scene.get("held") or {}
        box = control._target_box_reference or {}
        center_tool = np.asarray(held.get("center_tool"), dtype=float)
        expected = np.asarray(control._expected_local_center, dtype=float)
        if (
            float(box.get("confidence") or 0) < 0.65 or box.get("occluded")
            or held.get("count") != control.count or float(held.get("count_confidence") or 0) < 0.65
            or float(held.get("pose_confidence") or 0) < 0.45
            or center_tool.shape != (3,) or not np.isfinite(center_tool).all()
            or expected.shape != (3,) or not np.isfinite(expected).all()
        ):
            return self.recover_after_stall(reason, carrying)

        box_center = np.asarray(box["center"])
        across = np.array([np.cos(box["yaw"]), np.sin(box["yaw"]), 0.0])
        along = np.array([-across[1], across[0], 0.0])
        group = position + rotation @ center_tool - box_center
        lateral_error = float(expected[0] - group @ across)
        row_error = float(expected[1] - group @ along)
        release_z = float(box_center[2] + 0.053)
        if not (0.008 <= abs(lateral_error) <= 0.024 and abs(row_error) <= 0.022
                and 0.018 <= position[2] - release_z <= 0.042):
            return self.recover_after_stall(reason, carrying)

        hover = position + np.clip(lateral_error, -0.015, 0.015) * across
        landing = hover.copy()
        landing[2] = release_z
        self.approach = (hover, rotation.copy())
        self.stalled_release_batches.add(batch)
        control._place_box_frozen = True
        control._placement_goal = (landing, rotation.copy())
        control._target_clear_pose = (position.copy(), rotation.copy())
        control._target_path = [control._target_clear_pose]
        control._advance("PLACE")
        self.log("stalled_carry_staged_release", lateral_error_mm=1000 * lateral_error,
                 row_error_mm=1000 * row_error, goal_m=landing.tolist())

    def staged_release_servo(self, observation, target, rotation, *args, **kwargs):
        control = self.controller
        if control.stage == "PLACE" and control.batch_index in self.stalled_release_batches:
            pads = control._touch(observation)
            if not 0.85 <= min(pads) <= max(pads) <= 8.0:
                self.recover_after_stall("grip changed during staged set-down", carrying=True)
                self.approach = None
                return control._hold(), False
            if self.approach is not None:
                action, reached = self.servo_after_stall(observation, *self.approach, 0.003)
                if reached:
                    self.approach = None
                    control._metric = None
                    control._last_progress = control.total_steps
                return action, False
        return self.servo_after_stall(observation, target, rotation, *args, **kwargs)


class StalledCarryReleaseHybrid(EarlyContactRetreatHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, EarlyContactRetreat):
            self.active.controller = StalledCarryRelease(context)
            self.active.policy = self.active.controller
