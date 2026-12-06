"""Align a regrasp to the observed wrist pose at the preceding source release."""

import numpy as np
from evaluate_two10_retained_transport_return import (
    RetainedTransportReturn,
    RetainedTransportReturnHybrid,
)


class ReturnReleaseAnchor(RetainedTransportReturn):
    def __init__(self, context):
        super().__init__(context)
        self.release = None
        self.reposition = None
        self.anchored_batches = set()
        self.original_request = self.controller._request_alignment_observation
        self.previous_servo = self.controller._servo
        self.controller._request_alignment_observation = self.request_alignment
        self.controller._servo = self.servo

    def act(self, observation, task=""):
        controller = self.controller
        batch = controller.batch_index
        if (
            controller.stage == "RECOVER_SOURCE_OPEN" and batch in self.early_returns
            and (self.release is None or self.release[0] != batch)
        ):
            pose, _ = controller._snapshot_pose(observation)
            self.release = (batch, controller.total_steps, pose.copy())
        if self.reposition is not None and controller.stage != "DESCEND":
            self.reposition = None
        return super().act(observation, task)

    def request_alignment(self, observation, scene):
        controller = self.controller
        result = self.original_request(observation, scene)
        batch = controller.batch_index
        if (
            controller.stage != "DESCEND"
            or controller.current_report.get("alignment_mode") != "unknown_force_guided_probe"
            or self.release is None or self.release[0] != batch
            or controller.total_steps - self.release[1] > 160
            or batch in self.anchored_batches or max(controller._touch(observation)) >= 0.12
        ):
            return result

        wrist, _ = controller._snapshot_pose(observation)
        axis = controller._selected_rotation[:, 1].copy()
        axis[2] = 0.0
        axis_length = np.linalg.norm(axis)
        if not np.isfinite(axis_length) or axis_length < 0.5:
            return result
        axis /= axis_length
        error = float((self.release[2] - wrist) @ axis)
        if not 0.0015 <= abs(error) <= 0.008:
            return result

        correction = axis * np.clip(error, -0.005, 0.005)
        self.anchored_batches.add(batch)
        self.reposition = (wrist + correction, controller.total_steps)
        for target in (controller._preinsert, controller._pick, controller._high, controller._trial):
            target[:] += correction
        self.log("source_release_anchor", correction_mm=(1000 * correction).tolist(),
                 release_wrist_m=self.release[2].tolist())
        return result

    def servo(self, observation, target, rotation, *args, **kwargs):
        controller = self.controller
        if self.reposition is None or controller.stage != "DESCEND":
            return self.previous_servo(observation, target, rotation, *args, **kwargs)

        anchored_pose, start = self.reposition
        if max(controller._touch(observation)) >= 0.4 or controller.total_steps - start > 14:
            self.reposition = None
            controller._start_source_recovery("release-anchor reposition did not settle before descent")
            return controller._hold(), False
        action, reached = self.previous_servo(observation, anchored_pose, rotation, 0.0012, 0.001)
        if reached:
            self.reposition = None
            self.log("source_release_anchor_reached")
        return action, False


class ReturnReleaseAnchorHybrid(RetainedTransportReturnHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, RetainedTransportReturn):
            self.active.controller = ReturnReleaseAnchor(context)
            self.active.policy = self.active.controller
