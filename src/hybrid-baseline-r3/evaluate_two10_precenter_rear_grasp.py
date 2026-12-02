"""Move to a clear row position before descending on a long rear batch."""

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two10_reachable_short_placement import ReachableShortPlacement


class PrecenterRearGrasp(ReachableShortPlacement):
    def __init__(self, context):
        super().__init__(context)
        self.centering = None
        self.attempted = set()

    def start_centering(self, observation, pose, pads):
        controller = self.controller
        report = controller.current_report or {}
        if (
            controller.stage != "DESCEND" or controller.batch_index < 2
            or controller.count < 7 or sum(controller.batch_sizes[:controller.batch_index]) < 10
            or report.get("alignment_mode") != "unknown_force_guided_probe"
            or controller._repairing or max(pads) >= 0.2
        ):
            return
        attempt = controller.batch_index, controller.ledger["attempts"]
        if attempt in self.attempted:
            return
        row = np.asarray(controller._selected_rotation, dtype=float)[:2, 1]
        length = np.linalg.norm(row)
        if length < 0.5:
            return
        offset = np.r_[-0.002 * row / length, 0.0]
        point = pose + offset + [0.0, 0.0, 0.010]
        self.attempted.add(attempt)
        self.centering = (len(self.trace), point, offset)
        self.log("center_above_rear_group", offset_m=offset.tolist(), start_xyz=pose.tolist(),
                 target_xyz=point.tolist(), attempt=attempt[1])

    def act(self, observation, task=""):
        controller = self.controller
        pose = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        if self.centering is None:
            self.start_centering(observation, pose, pads)
        if self.centering is None:
            return super().act(observation, task)

        started, target, offset = self.centering
        error = target - pose
        distance = float(np.linalg.norm(error))
        if max(pads) >= 0.35 or len(self.trace) - started >= 14:
            self.centering = None
            controller._start_source_recovery("could not establish an empty high source centering pose")
            self.log("center_above_rear_group_aborted", residual_mm=distance * 1000)
            return super().act(observation, task)
        if distance <= 0.001:
            controller._pick = controller._pick + offset
            controller._trial = controller._trial + offset
            controller._waypoint_reached()
            self.centering = None
            self.log("center_above_rear_group_confirmed", residual_mm=distance * 1000, wrist_xyz=pose.tolist())
            return super().act(observation, task)

        action = controller._hold()
        delta = error * min(0.45, 0.003 / distance)
        action[:3] = np.clip(delta / controller.translation_scale, -1, 1)
        self.trace.append({
            "step": len(self.trace), "phase": "CENTER_ABOVE_SOURCE", "action": action.tolist(),
            "wrist_xyz": pose.tolist(), "opening": float(observation["observation.state"][7]),
            "pads_n": pads.tolist(),
        })
        return action


if __name__ == "__main__":
    evaluation.CrossColumnVisual = PrecenterRearGrasp
    evaluation.main()
