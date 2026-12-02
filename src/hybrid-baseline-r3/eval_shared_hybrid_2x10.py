"""Evaluate existing visual transfer controllers with the shared FiLM checkpoint."""

import argparse
import json
from dataclasses import asdict
from math import atan2
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from bench_narrow_single_grasp import NarrowSingleTransfer
from egl_device_index import pin_egl_device
from eval_unassisted_2x5 import SourceRecovery
from eval_visual_four_deposits_2x10 import FourTransferGrasp, FullPlanPolicy
from eval_visual_full_nine_plus_one_2x10 import FullNinePlusOnePolicy
from geometry_grasp_policy import MAX_PHASE_STEPS
from plan_prefix_policy import PlanPrefixPolicy
from visual_regrasp_goal import VisualRegraspGoal


def native_target_pose(env):
    body = env._target_bin_body
    center = env.data.xpos[body]
    rotation = env.data.xmat[body].reshape(3, 3)
    return np.array([center[0], center[1], atan2(rotation[1, 0], rotation[0, 0])])


class TargetPoseDiagnostic(FullNinePlusOnePolicy):
    """Replace only the reset target pose with simulator truth for an ablation."""

    def act(self, observation, task=""):
        if self.control_step != 0:
            return super().act(observation, task)
        self.geometry.target_pose = native_target_pose(self.env)
        return SourceRecovery.act(self, observation, task)


class TwoViewTargetPolicy(FullNinePlusOnePolicy):
    """Replace the reset pose estimate with the two-camera model."""

    def __init__(self, actor, geometry, estimator, target_weights, two_view_weights, oracle_yaw=False):
        import torch
        from fit_two_view_target_2x10 import TwoViewTargetPose

        super().__init__(actor, geometry, estimator, target_weights)
        self.two_view = TwoViewTargetPose().eval()
        self.two_view.load_state_dict(torch.load(two_view_weights, map_location="cpu", weights_only=True))
        self.oracle_yaw = oracle_yaw

    def act(self, observation, task=""):
        if self.control_step != 0:
            return super().act(observation, task)
        import torch
        from fit import LABEL_CENTER, LABEL_SCALE
        from fit_two_view_lateral import full_crop, left_crop, model_input

        front = VisualRegraspGoal.front(observation)[:, :, ::-1]
        wrist = observation["observation.images.left_wrist"][:, :, ::-1]
        with torch.inference_mode():
            pose = self.two_view(model_input([full_crop(front)]), model_input([left_crop(wrist)]))[0].numpy()
        pose = pose * LABEL_SCALE + LABEL_CENTER
        if self.oracle_yaw:
            pose[2] = native_target_pose(self.env)[2]
        self.geometry.target_pose = pose
        return SourceRecovery.act(self, observation, task)


class TwoViewSourceGoal(VisualRegraspGoal):
    """Keep source inventory estimation and replace the RGB reset pose head."""

    def __init__(self, occupancy, source_weights, device, two_view_weights):
        import torch
        from fit_two_view_target_2x10 import TwoViewTargetPose

        super().__init__(occupancy, source_weights, device)
        self.two_view = TwoViewTargetPose().eval()
        self.two_view.load_state_dict(torch.load(two_view_weights, map_location="cpu", weights_only=True))

    def observe_reset(self, observation):
        import torch
        from fit_source import LABEL_CENTER, LABEL_SCALE
        from fit_two_view_lateral import model_input
        from fit_two_view_source_2x10 import front_crop

        super().observe_reset(observation)
        front = self.front(observation)[:, :, ::-1]
        wrist = observation["observation.images.right_wrist"][:, :, ::-1]
        with torch.inference_mode():
            pose = self.two_view(model_input([front_crop(front)]), model_input([wrist]))[0].numpy()
        self.pose = pose * LABEL_SCALE + LABEL_CENTER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("first_grasp", type=int, choices=range(2, 10))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument("--oracle-target-pose", action="store_true")
    pose.add_argument("--two-view-target-pose", type=Path)
    parser.add_argument("--two-view-source-pose", type=Path)
    parser.add_argument("--oracle-yaw", action="store_true")
    args = parser.parse_args()
    if args.oracle_yaw and not args.two_view_target_pose:
        parser.error("--oracle-yaw requires --two-view-target-pose")
    if args.oracle_target_pose and args.first_grasp != 9:
        parser.error("Oracle target pose ablation is defined for the 9+1 branch")
    if args.two_view_target_pose and args.first_grasp == 5:
        parser.error("The fixed 5+5 control uses its original target head")

    source = Path(__file__).resolve().parent
    renderer = pin_egl_device()
    actor = PlanPrefixPolicy(args.checkpoint, "2x10", 8, args.seed, False)
    source_inputs = (
        source / "source-occupancy-seed-isolated-weights/current-lr-1e-03-step-0900.pt",
        source / "reset-pose-2x10-weights/lr-3e-04-step-0400.pt",
        actor.device,
    )
    if args.two_view_source_pose:
        estimator = TwoViewSourceGoal(*source_inputs, args.two_view_source_pose)
    else:
        estimator = VisualRegraspGoal(*source_inputs)
    target_weights = source.parent / "target-pose-probe-2x10/model.pt"
    if args.first_grasp == 5:
        geometry = FourTransferGrasp(actor, estimator)
        policy = FullPlanPolicy(actor, geometry, estimator, target_weights)
    elif args.first_grasp == 9:
        MAX_PHASE_STEPS["close"] = 65
        geometry = NarrowSingleTransfer(actor, estimator, extended_reach=True)
        if args.two_view_target_pose:
            policy = TwoViewTargetPolicy(
                actor, geometry, estimator, target_weights, args.two_view_target_pose, oracle_yaw=args.oracle_yaw,
            )
        else:
            policy_type = TargetPoseDiagnostic if args.oracle_target_pose else FullNinePlusOnePolicy
            policy = policy_type(actor, geometry, estimator, target_weights)
    else:
        from scheduled_transfer_2x10 import ScheduledTransferGrasp

        geometry = ScheduledTransferGrasp(actor, estimator, args.first_grasp)
        if args.two_view_target_pose:
            policy = TwoViewTargetPolicy(actor, geometry, estimator, target_weights, args.two_view_target_pose)
        else:
            policy = FullNinePlusOnePolicy(actor, geometry, estimator, target_weights)

    runner = make_cookie_benchmark(
        "2x10", profile=args.profile, source_column="1", first_grasp=args.first_grasp,
        max_steps=3200, prompt_style="task",
    )
    env = runner.create_env(render_cameras=True)
    try:
        score = runner.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    result = {
        "checkpoint": str(args.checkpoint), "renderer": renderer,
        "first_grasp": args.first_grasp, "native_report": asdict(score),
        "oracle_target_pose": args.oracle_target_pose, "controller_target_xy_yaw": geometry.target_pose.tolist(),
        "oracle_yaw": args.oracle_yaw,
        "two_view_target_pose": str(args.two_view_target_pose) if args.two_view_target_pose else None,
        "two_view_source_pose": str(args.two_view_source_pose) if args.two_view_source_pose else None,
        "controller_source_xy_yaw": estimator.pose.tolist(),
        "grasp_attempts": policy.grasp_attempts, "source_events": geometry.events,
        "later_transfers": geometry.second_column_evidence() if args.first_grasp == 9 else geometry.later_evidence(),
        "trace": policy.trace,
    }
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
