"""Evaluate the complementary second transfer from a normal A3 reset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import ComplementaryBatchController
from egl_device_index import pin_egl_device
from eval_visual_first_deposit_2x10 import PlacementAwareGrasp, VisualPlacementPolicy
from prefix_policy import PrefixPolicy
from visual_regrasp_goal import VisualRegraspGoal


class TwoTransferGrasp(PlacementAwareGrasp):
    def __init__(self, actor, estimator, enable_second):
        super().__init__(actor, enable_placement=True)
        self.source_estimator = estimator
        self.enable_second = enable_second

    def reset(self, context):
        super().reset(context)
        self.second = None
        self.second_start = None
        self.second_end = None

    def act(self, observation, task=""):
        first_finished = self.placement is not None and self.placement.finished and self.placement.failure is None
        if self.enable_second and first_finished and self.second is None:
            goal = self.source_estimator.first_group(5)
            self.second_start = self.control_step
            self.second = ComplementaryBatchController(
                self.env, goal["goal_xyz_m"], goal["source_pose_xy_yaw"][2],
                self.target_pose, self.second_start,
            )
        if self.second is not None and not self.second.finished:
            action = self.second.act(observation, task)
            self.control_step += 1
            if self.second.finished:
                self.second_end = self.control_step
                self.actor.model._action_queue.clear()
                self.actor.step = 0
            return action
        return super().act(observation, task)

    def second_evidence(self):
        second = self.second
        if second is None:
            return None
        return {
            "second_goal_xyz_m": second.second_goal.tolist(), "geometry_events": second.grasp.events,
            "phase_transitions": second.transitions, "loaded_handoff": second.handoff,
            "failure": second.failure, "placement_failure": second.second_deposit.failure if second.second_deposit else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("first_grasp", type=int, choices=(5,))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-pose", type=Path, required=True)
    parser.add_argument("--source-occupancy", type=Path, required=True)
    parser.add_argument("--target-pose", type=Path, required=True)
    parser.add_argument("--second-deposit", action="store_true")
    args = parser.parse_args()

    renderer = pin_egl_device()
    actor = PrefixPolicy(args.checkpoint, "2x10", 8, args.seed)
    estimator = VisualRegraspGoal(args.source_occupancy, args.source_pose, actor.device)
    geometry = TwoTransferGrasp(actor, estimator, args.second_deposit)
    policy = VisualPlacementPolicy(actor, geometry, estimator, args.target_pose)
    runner = make_cookie_benchmark("2x10", profile=args.profile, source_column="1",
                                  first_grasp=args.first_grasp, max_steps=3200)
    env = runner.create_env(render_cameras=True)
    try:
        result = runner.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    placement = geometry.placement
    evidence = {
        "seed": args.seed, "checkpoint": str(args.checkpoint), "task": "2x10",
        "native_report": asdict(result), "renderer": renderer, "second_deposit_enabled": args.second_deposit,
        "requested_first_load": policy.first_count, "grasp_attempts": policy.grasp_attempts,
        "source_events": geometry.events, "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "placement_start_step": geometry.placement_step, "placement_end_step": geometry.placement_completed,
        "placement": {
            "target_column": placement.target_column, "phase_transitions": placement.transitions,
            "failure": placement.failure, "servo_trace": placement.trace,
        } if placement is not None else None,
        "second_batch_start_step": geometry.second_start,
        "second_batch_end_step": geometry.second_end,
        "second_batch": geometry.second_evidence(),
        "trace": policy.trace,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
