"""Transfer a 9+1 first column from a normal reset, then resume shared ACT."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from egl_device_index import pin_egl_device
from eval_visual_first_deposit_2x10 import VisualPlacementPolicy
from geometry_grasp_policy import MAX_PHASE_STEPS, GeometryGraspPolicy
from prefix_policy import PrefixPolicy
from probe_last_cookie_after_nine import LastCookieController
from probe_nine_deposit import NineThenDeposit
from visual_regrasp_goal import VisualRegraspGoal


class ObservedNineTransfer(NineThenDeposit):
    def measure_handoff(self, observation, phase):
        self.handoffs.append({
            "step": self.step, "phase": phase, "wrist": observation["observation.eef_pose"][:3].tolist(),
            "force_n": observation["observation.force"][12:14].tolist(),
            "opening": float(observation["observation.state"][7]),
        })


class NinePlusOneGrasp(GeometryGraspPolicy):
    def __init__(self, actor, estimator):
        super().__init__(actor)
        self.estimator = estimator

    def reset(self, context):
        super().reset(context)
        self.context = context
        self.target_pose = None
        self.control_step = 0
        self.nine = None
        self.one = None
        self.nine_start = None
        self.one_start = None
        self.resume_step = None

    def act(self, observation, task=""):
        current_step = self.control_step
        self.control_step += 1
        if self.goal is None or self.resume_step is not None:
            return self.actor.act(observation, task)
        if self.nine is None:
            self.nine = ObservedNineTransfer(self.goal, self.target_pose)
            self.nine.bind_env(self.env)
            self.nine.reset(self.context)
            self.nine_start = current_step
        if not self.nine.finished:
            return self.nine.act(observation, task)
        if self.nine.failure is None and self.nine.deposit is not None and self.nine.deposit.failure is None:
            if self.one is None:
                self.one = LastCookieController(
                    self.env, self.goal, self.estimator.pose[2], self.target_pose, current_step,
                )
                self.one_start = current_step
                print(f"Starting the one-cookie complement at step {current_step}", flush=True)
            if not self.one.finished:
                return self.one.act(observation, task)
        return self.after_first_column(observation, task, current_step)

    def after_first_column(self, observation, task, current_step):
        self.resume_step = current_step
        self.actor.model._action_queue.clear()
        self.actor.step = 0
        print(f"Resuming ACT at step {current_step}", flush=True)
        return self.actor.act(observation, task)


def main(geometry_class=NinePlusOneGrasp, policy_class=VisualPlacementPolicy):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-pose", required=True, type=Path)
    parser.add_argument("--source-occupancy", required=True, type=Path)
    parser.add_argument("--target-pose", required=True, type=Path)
    args = parser.parse_args()

    renderer = pin_egl_device()
    MAX_PHASE_STEPS["close"] = 65
    actor = PrefixPolicy(args.checkpoint, "2x10", 8, args.seed)
    estimator = VisualRegraspGoal(args.source_occupancy, args.source_pose, actor.device)
    geometry = geometry_class(actor, estimator)
    policy = policy_class(actor, geometry, estimator, args.target_pose)
    runner = make_cookie_benchmark("2x10", profile=args.profile, source_column="1", first_grasp=9, max_steps=3200)
    env = runner.create_env(render_cameras=True)
    try:
        result = runner.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    nine, one = geometry.nine, geometry.one
    evidence = {
        "seed": args.seed, "task": "2x10", "native_report": asdict(result), "renderer": renderer,
        "checkpoint": str(args.checkpoint), "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "nine_start_step": geometry.nine_start, "complement_start_step": geometry.one_start,
        "actor_resume_step": geometry.resume_step,
        "nine": {"grasp": nine.pick.geometry.events, "handoffs": nine.handoffs, "failure": nine.failure,
                 "placement_failure": nine.deposit.failure if nine.deposit else None} if nine else None,
        "complement": {"grasp": one.grasp.events, "handoffs": one.handoff, "failure": one.failure,
                       "placement_failure": one.second_deposit.failure if one.second_deposit else None}
        if one else None,
        "trace": policy.trace,
    }
    if hasattr(geometry, "second_column_evidence"):
        evidence["second_column"] = geometry.second_column_evidence()
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
