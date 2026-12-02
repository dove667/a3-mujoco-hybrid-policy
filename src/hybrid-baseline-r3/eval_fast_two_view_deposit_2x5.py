"""Evaluate a visual first-column deposit within the native 2×5 budget."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from egl_device_index import pin_egl_device
from fit import LABEL_CENTER, LABEL_SCALE
from fit_two_view_lateral import TwoViewLateral, full_crop, left_crop, model_input
from eval_visual_first_deposit_2x10 import PlacementAwareGrasp, VisualPlacementPolicy
from prefix_policy import PrefixPolicy
from probe_fast_full_column_2x5 import FastFullColumnDeposit
from probe_second_fast_transfer_2x5 import FastSecondTransfer
from visual_regrasp_goal import VisualRegraspGoal


class FullColumnGrasp(PlacementAwareGrasp):
    def __init__(self, actor):
        super().__init__(actor, enable_placement=False)

    def act(self, observation, task=""):
        step = self.control_step
        if self.placement is None and self.phase == "learned" and self.events and step <= 250:
            secured = self.events[-1]["reason"] == "bilateral_contact_in_secure_jaw_range"
            _, y, z = observation["observation.eef_pose"][:3]
            pads = observation["observation.force"][12:14]
            if secured and y < 0.173 and z > 0.820 and min(pads) >= 0.8:
                self.placement_step = step
                self.placement = FastFullColumnDeposit(self.env, self.target_pose, observation, 0)
        return super().act(observation, task)


class TwoColumnGrasp(FullColumnGrasp):
    def __init__(self, actor, estimator):
        super().__init__(actor)
        self.estimator = estimator

    def reset(self, context):
        super().reset(context)
        self.second = None
        self.second_end = None

    def act(self, observation, task=""):
        if self.second is None and self.placement_completed is not None and self.placement.failure is None:
            goal = self.estimator.first_group()
            self.second = FastSecondTransfer(
                self.env, goal["goal_xyz_m"], goal["source_pose_xy_yaw"][2],
                self.target_pose, self.control_step,
            )
        if self.second is None or self.second.failure is not None:
            return super().act(observation, task)
        if self.second.finished:
            deposit = self.second.second_deposit
            if deposit.failure is None:
                self.control_step += 1
                return self.env.last_applied_action.copy()
            return super().act(observation, task)
        action = self.second.act(observation, task)
        self.control_step += 1
        if self.second.finished:
            self.second_end = self.control_step
        return action

    def second_evidence(self):
        if self.second is None:
            return None
        controller = self.second
        deposit = controller.second_deposit
        return {
            "goal_xyz_m": controller.second_goal.tolist(),
            "grasp_events": controller.grasp.events,
            "transitions": controller.transitions,
            "end_step": self.second_end,
            "failure": controller.failure,
            "deposit_failure": deposit.failure if deposit else None,
            "deposit_trace": deposit.trace if deposit else None,
        }


class RefinedLateralPosePolicy(VisualPlacementPolicy):
    def __init__(self, actor, geometry, estimator, target_weights, lateral_weights, longitudinal_weights=None):
        super().__init__(actor, geometry, estimator, target_weights)
        self.lateral = TwoViewLateral().eval()
        self.lateral.load_state_dict(torch.load(lateral_weights, map_location="cpu", weights_only=True))
        self.original_x = None
        self.original_y = None
        self.two_view_y = None
        self.longitudinal = None
        if longitudinal_weights is not None:
            self.longitudinal = TwoViewLateral().eval()
            self.longitudinal.load_state_dict(torch.load(longitudinal_weights, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def act(self, observation, task=""):
        is_reset = self.control_step == 0
        command = super().act(observation, task)
        if is_reset:
            front = VisualRegraspGoal.front(observation)
            wrist = observation["observation.images.left_wrist"]
            front_roi = model_input([full_crop(front[:, :, ::-1])])
            wrist_roi = model_input([left_crop(wrist[:, :, ::-1])])
            correction = self.lateral(front_roi, wrist_roi)
            self.original_x = float(self.geometry.target_pose[0])
            self.original_y = float(self.geometry.target_pose[1])
            self.geometry.target_pose[0] = float(correction[0]) * LABEL_SCALE[0] + LABEL_CENTER[0]
            if self.longitudinal is not None:
                estimate = float(self.longitudinal(front_roi, wrist_roi)[0])
                self.two_view_y = float(estimate * LABEL_SCALE[1] + LABEL_CENTER[1])
                self.geometry.target_pose[1] = (self.original_y + self.two_view_y) / 2
        return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-pose", required=True, type=Path)
    parser.add_argument("--source-occupancy", required=True, type=Path)
    parser.add_argument("--target-pose", required=True, type=Path)
    parser.add_argument("--lateral-pose", required=True, type=Path)
    parser.add_argument("--longitudinal-pose", type=Path)
    parser.add_argument("--second-transfer", action="store_true")
    args = parser.parse_args()
    renderer = pin_egl_device()
    actor = PrefixPolicy(args.checkpoint, "2x5", 8, args.seed)
    estimator = VisualRegraspGoal(args.source_occupancy, args.source_pose, actor.device)
    geometry = TwoColumnGrasp(actor, estimator) if args.second_transfer else FullColumnGrasp(actor)
    policy = RefinedLateralPosePolicy(
        actor, geometry, estimator, args.target_pose, args.lateral_pose, args.longitudinal_pose,
    )
    policy.task_name = "2x5"
    runner = make_cookie_benchmark("2x5", profile=args.profile, source_column="1", max_steps=500)
    env = runner.create_env(render_cameras=True)
    try:
        score = runner.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    placement = geometry.placement
    result = {
        "seed": args.seed, "task": "2x5", "checkpoint": str(args.checkpoint), "native_report": asdict(score), "fast_deposit": True,
        "renderer": renderer, "source_grasp_events": geometry.events,
        "target_pose_xy_yaw": geometry.target_pose.tolist(), "original_predicted_x": policy.original_x,
        "original_predicted_y": policy.original_y, "two_view_predicted_y": policy.two_view_y,
        "placement_start_step": geometry.placement_step, "placement_end_step": geometry.placement_completed,
        "placement": {"column": placement.target_column, "failure": placement.failure,
                      "phase_transitions": placement.transitions, "servo_trace": placement.trace}
        if placement else None,
        "second_transfer_enabled": args.second_transfer,
        "second_transfer": geometry.second_evidence() if args.second_transfer else None,
        "trace": policy.trace,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
