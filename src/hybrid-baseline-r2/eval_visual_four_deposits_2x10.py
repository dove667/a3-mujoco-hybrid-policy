"""Run the four-transfer 5+5 plan from a normal 2×10 reset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from egl_device_index import pin_egl_device
from eval_visual_first_deposit_2x10 import VisualPlacementPolicy
from eval_visual_two_deposits_2x10 import TwoTransferGrasp
from prefix_policy import PrefixPolicy
from probe_fourth_batch_2x10 import FourthBatchController
from probe_third_batch_2x10 import ThirdBatchController
from visual_regrasp_goal import VisualRegraspGoal


def placed(controller):
    return (controller is not None and controller.finished and controller.failure is None
            and controller.second_deposit is not None and controller.second_deposit.failure is None)


class FourTransferGrasp(TwoTransferGrasp):
    def __init__(self, actor, estimator):
        super().__init__(actor, estimator, enable_second=True)

    def reset(self, context):
        super().reset(context)
        self.later = []
        self.plan_failure = None

    @property
    def plan_complete(self):
        return len(self.later) == 2 and placed(self.later[-1])

    def act(self, observation, task=""):
        previous = self.later[-1] if self.later else self.second
        if (placed(previous) and self.plan_failure is None and len(self.later) < 2):
            factory = (ThirdBatchController, FourthBatchController)[len(self.later)]
            goal = self.source_estimator.first_group(5)
            try:
                controller = factory(
                    self.env, goal["goal_xyz_m"], goal["source_pose_xy_yaw"][2],
                    self.target_pose, self.control_step,
                )
            except ValueError as error:
                self.plan_failure = str(error)
            else:
                self.later.append(controller)
                print(f"Starting transfer {len(self.later) + 2} at step {self.control_step}", flush=True)
        if self.later and not self.later[-1].finished:
            current = self.later[-1]
            action = current.act(observation, task)
            self.control_step += 1
            if current.finished:
                self.actor.model._action_queue.clear()
                self.actor.step = 0
                print(f"Transfer {len(self.later) + 2} ended at {self.control_step}, completed={placed(current)}",
                      flush=True)
            return action
        return super().act(observation, task)

    def later_evidence(self):
        return [{
            "goal_xyz_m": controller.second_goal.tolist(), "grasp": controller.grasp.events,
            "transitions": controller.transitions, "lift_handoff": controller.handoff,
            "failure": controller.failure, "placed": placed(controller),
            "placement_failure": controller.second_deposit.failure if controller.second_deposit else None,
        } for controller in self.later]


class FullPlanPolicy(VisualPlacementPolicy):
    @property
    def finished(self):
        return self.geometry.plan_complete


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
    args = parser.parse_args()

    renderer = pin_egl_device()
    actor = PrefixPolicy(args.checkpoint, "2x10", 8, args.seed)
    estimator = VisualRegraspGoal(args.source_occupancy, args.source_pose, actor.device)
    geometry = FourTransferGrasp(actor, estimator)
    policy = FullPlanPolicy(actor, geometry, estimator, args.target_pose)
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
        "native_report": asdict(result), "renderer": renderer, "four_deposit_plan": True,
        "requested_first_load": policy.first_count, "grasp_attempts": policy.grasp_attempts,
        "source_events": geometry.events, "target_pose_xy_yaw": geometry.target_pose.tolist(),
        "placement_start_step": geometry.placement_step, "placement_end_step": geometry.placement_completed,
        "placement": {
            "target_column": placement.target_column, "phase_transitions": placement.transitions,
            "failure": placement.failure, "servo_trace": placement.trace,
        } if placement is not None else None,
        "second_batch_start_step": geometry.second_start,
        "second_batch_end_step": geometry.second_end,
        "second_batch": geometry.second_evidence(), "later_batches": geometry.later_evidence(),
        "plan_failure": geometry.plan_failure,
        "trace": policy.trace,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
