"""Compare visual source grasp with and without observation-driven first placement."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from egl_device_index import pin_egl_device
from eval_unassisted_2x5 import SourceRecovery
from fit import LABEL_CENTER, LABEL_SCALE, crop, make_model
from geometry_deposit_2x10 import FirstDepositServo
from geometry_grasp_policy import GeometryGraspPolicy
from prefix_policy import PrefixPolicy
from visual_regrasp_goal import VisualRegraspGoal


class PlacementAwareGrasp(GeometryGraspPolicy):
    def __init__(self, actor, enable_placement):
        super().__init__(actor)
        self.enable_placement = enable_placement

    def reset(self, context):
        super().reset(context)
        self.placement = None
        self.placement_step = None
        self.placement_completed = None
        self.target_pose = None
        self.control_step = 0

    def act(self, observation, task=""):
        step = self.control_step
        self.control_step += 1
        if self.placement is not None and not self.placement.finished:
            action = self.placement.act(observation)
            if self.placement.finished:
                self.placement_completed = step + 1
                self.actor.model._action_queue.clear()
                self.actor.step = 0
            return action
        if self.enable_placement and self.placement is None and self.phase == "learned" and self.events:
            secured = self.events[-1]["reason"] == "bilateral_contact_in_secure_jaw_range"
            _, y, z = observation["observation.eef_pose"][:3]
            pads = observation["observation.force"][12:14]
            if secured and step < 300 and y < 0.175 and z > 0.823 and min(pads) >= 0.8:
                self.placement_step = step
                self.placement = FirstDepositServo(self.env, self.target_pose, self.count, observation)
                return self.placement.act(observation)
        return super().act(observation, task)

    def set_load(self, count):
        super().set_load(count)
        self.count = count


class VisualPlacementPolicy(SourceRecovery):
    def __init__(self, actor, geometry, estimator, target_weights):
        super().__init__(actor, None, geometry, estimator, assist_stage="first", task_name="2x10")
        self.target_head = make_model().eval()
        self.target_head.load_state_dict(torch.load(target_weights, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def act(self, observation, task=""):
        if self.control_step == 0:
            front = VisualRegraspGoal.front(observation)
            pixels = torch.from_numpy(crop(front[:, :, ::-1])).permute(2, 0, 1).float()[None] / 255
            self.geometry.target_pose = self.target_head(pixels)[0].numpy() * LABEL_SCALE + LABEL_CENTER
        return super().act(observation, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("first_grasp", type=int, choices=range(1, 10))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-pose", type=Path, required=True)
    parser.add_argument("--source-occupancy", type=Path, required=True)
    parser.add_argument("--target-pose", type=Path, required=True)
    parser.add_argument("--deposit", action="store_true")
    args = parser.parse_args()

    renderer = pin_egl_device()
    actor = PrefixPolicy(args.checkpoint, "2x10", 8, args.seed)
    geometry = PlacementAwareGrasp(actor, args.deposit)
    estimator = VisualRegraspGoal(args.source_occupancy, args.source_pose, actor.device)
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
        "native_report": asdict(result), "renderer": renderer, "deposit_enabled": args.deposit,
        "requested_first_load": policy.first_count, "grasp_attempts": policy.grasp_attempts,
        "source_events": geometry.events, "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "placement_start_step": geometry.placement_step, "placement_end_step": geometry.placement_completed,
        "placement": {
            "target_column": placement.target_column, "phase_transitions": placement.transitions,
            "failure": placement.failure, "servo_trace": placement.trace,
        } if placement is not None else None,
        "trace": policy.trace,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
