"""Test a second complete 2×5 transfer in the remaining native time budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import ComplementaryBatchController
from probe_fast_full_column_2x5 import FastFullColumnDeposit
from record_native_success import NativeSuccessReplay


class FastSecondTransfer(ComplementaryBatchController):
    def travel(self, observation, target, speed, counter):
        steps = getattr(self, counter) + 1
        setattr(self, counter, steps)
        pads = observation["observation.force"][12:14]
        self.no_pad_steps = self.no_pad_steps + 1 if min(pads) < 0.20 else 0
        if self.no_pad_steps >= 4 or steps >= 100:
            self.failure = f"{counter} contact or duration limit"
            return self.env.last_applied_action.copy(), False
        return self.grasp.cartesian_action(target, observation, speed)

    def lift(self, observation):
        if self.lift_goal is None:
            self.lift_goal = np.array([*observation["observation.eef_pose"][:2], 0.840])
            self.transitions.append({"step": self.step, "phase": "second_lift"})
        command, reached = self.travel(observation, self.lift_goal, 0.004, "lift_steps")
        if reached:
            self.carry_goal = np.array([self.target_pose[0] + 0.030, 0.151, 0.840])
            self.transitions.append({"step": self.step, "phase": "second_loaded_transit"})
        return command

    def carry(self, observation):
        command, reached = self.travel(observation, self.carry_goal, 0.006, "carry_steps")
        if reached:
            self.second_deposit = FastFullColumnDeposit(self.env, self.target_pose, observation, 1)
            self.transitions.append({"step": self.step, "phase": "second_deposit"})
        return command


class SecondTransferReplay(NativeSuccessReplay):
    def __init__(self, rollout, visual_goal):
        super().__init__(rollout["trace"], rollout["seed"])
        self.trigger = rollout["placement_end_step"]
        self.target_pose = rollout["target_pose_xy_yaw"]
        self.visual_goal = visual_goal
        self.controller = None

    @property
    def finished(self):
        return self.controller is not None and self.controller.finished

    def target_ids(self):
        return [i for i in range(self.env.task_config.cookie_count) if self.env.privileged_cookie_in_target(i)]

    def act(self, observation, task=""):
        if self.step < self.trigger:
            return super().act(observation, task)
        if self.controller is None:
            expected = self.rows[self.step]
            wrist = observation["observation.eef_pose"][:3]
            if np.max(np.abs(wrist - np.asarray(expected["wrist_xyz"]))) > 1e-5:
                raise ValueError("Post-release robot state did not reproduce")
            if self.target_ids() != list(range(5)):
                raise ValueError("The replay must hold the original five target identities")
            self.controller = FastSecondTransfer(
                self.env, self.visual_goal["goal_xyz_m"], self.visual_goal["source_pose_xy_yaw"][2],
                self.target_pose, self.step,
            )
        self.step += 1
        return self.controller.act(observation, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(691100, 691104))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root / f"visual-fast-two-view-2x5-screen/{args.seed}.json"
    rollout = json.loads(source.read_text())
    other = json.loads((root / f"first-grasp-geometry-expansion/{args.seed}-geometry.json").read_text())
    config = rollout["native_report"]["randomization"]
    if config["cookie_positions"] != other["native_report"]["randomization"]["cookie_positions"]:
        raise ValueError("Saved reset source pose concerns a different physical scene")
    policy = SecondTransferReplay(rollout, other["visual_goal"])
    runner = make_cookie_benchmark(
        "2x5", profile=config["profile"], source_column=str(config["source_column"]),
        prompt_style=config["prompt_style"], max_steps=500,
    )
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(policy, args.seed, env=env)
        target = policy.target_ids()
    finally:
        env.close()
    control = policy.controller
    proof = {
        "seed": args.seed, "second_transfer_start": policy.trigger, "steps": result.steps, "target_ids": target,
        "source_count": result.cookies_in_source, "native_success": result.success,
        "program_failure": control.failure, "grasp_events": control.grasp.events,
        "transitions": control.transitions, "deposit_phase": control.second_deposit.phase if control.second_deposit else None,
        "deposit_failure": control.second_deposit.failure if control.second_deposit else None,
    }
    args.output.write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
