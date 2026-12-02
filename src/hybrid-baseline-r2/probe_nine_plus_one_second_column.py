"""Replay a verified first column and test the remaining 9+1 plan in 2×10."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import SOURCE_PITCH_M, HoldCommands
from eval_visual_nine_plus_one_2x10 import ObservedNineTransfer
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_fourth_batch_2x10 import DeepSourceGrasp
from probe_last_cookie_after_nine import LastCookieController, SingleCookieGrasp
from record_native_success import NativeSuccessReplay
from visual_regrasp_goal import PINCH_HEIGHT_M


def move_to_other_column(deposit, env, target_pose):
    slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
    # FirstDepositServo and LastRowDeposit use these per-column lateral offsets.
    column_centers = np.unique(slots[:, 0]) + np.array([0.005, 0.003])
    current, other = deposit.target_column, 1 - deposit.target_column
    yaw = target_pose[2]
    shift = (column_centers[other] - column_centers[current]) * np.array([np.cos(yaw), np.sin(yaw), 0])
    deposit.place += shift
    deposit.above += shift
    deposit.retreat += shift
    deposit.target_column = other


class DeepSingleCookieGrasp(DeepSourceGrasp, SingleCookieGrasp):
    """Use the high approach for the final source row and a single-cookie closure."""


class SecondColumnReplay(NativeSuccessReplay):
    def __init__(self, source):
        super().__init__(source["trace"], source["seed"])
        self.fork = source["actor_resume_step"]
        self.prior = set(range(10))
        self.target_pose = source["target_pose_xy_yaw"]
        positions = np.asarray(source["native_report"]["randomization"]["cookie_positions"])
        self.nine_goal = np.array([*positions[10:19, :2].mean(axis=0), PINCH_HEIGHT_M])
        self.one_goal = np.array([*positions[19, :2], PINCH_HEIGHT_M])
        axis = self.one_goal - self.nine_goal
        self.yaw = np.arctan2(-axis[0], axis[1])
        self.nine = None
        self.one = None
        self.first_prior_loss = None
        self.nine_result = None
        self.approach_peak_force_n = 0.0
        self.approach_last_wrist = None

    def reset(self, context):
        super().reset(context)
        self.context = context

    @property
    def finished(self):
        return (self.one is not None and self.one.finished
                or self.nine is not None and self.nine.finished
                and (self.nine.failure or self.nine.deposit.failure))

    def target_ids(self):
        return {i for i in range(self.env.task_config.cookie_count) if self.env.privileged_cookie_in_target(i)}

    def act(self, observation, task=""):
        if self.step < self.fork:
            return super().act(observation, task)
        target = self.target_ids()
        if self.nine is None:
            if target != self.prior:
                raise ValueError(f"Expected the first ten at the replay fork, found {sorted(target)}")
            self.nine = ObservedNineTransfer(self.nine_goal, self.target_pose)
            self.nine.bind_env(self.env)
            self.nine.reset(self.context)
        if self.first_prior_loss is None and not self.prior <= target:
            self.first_prior_loss = self.step
        self.step += 1
        if not self.nine.finished:
            if self.nine.pick.geometry.phase == "approach":
                force = float(max(observation["observation.force"][12:14]))
                self.approach_peak_force_n = max(self.approach_peak_force_n, force)
                self.approach_last_wrist = observation["observation.eef_pose"][:3].tolist()
            before = self.nine.deposit
            command = self.nine.act(observation, task)
            if before is None and self.nine.deposit is not None:
                move_to_other_column(self.nine.deposit, self.env, self.target_pose)
            return command
        if self.one is None:
            self.nine_result = sorted(target)
            axis = np.array([-np.sin(self.yaw), np.cos(self.yaw), 0])
            anchor = self.one_goal - 5 * SOURCE_PITCH_M * axis
            self.one = LastCookieController(self.env, anchor, self.yaw, self.target_pose, self.step - 1)
            self.one.grasp = DeepSingleCookieGrasp(HoldCommands(self.env), "fast")
            self.one.grasp.bind_env(self.env)
            self.one.grasp.set_load(1)
            self.one.grasp.events = []
            self.one.grasp.reset_grasp()
            self.one.grasp.set_goal(self.one_goal)
        before = self.one.second_deposit
        command = self.one.act(observation, task)
        if before is None and self.one.second_deposit is not None:
            move_to_other_column(self.one.second_deposit, self.env, self.target_pose)
        return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approach-budget", type=int, default=60)
    args = parser.parse_args()
    if not 60 <= args.approach_budget <= 120:
        parser.error("--approach-budget must be between 60 and 120")
    source = json.loads(args.source.read_text())
    config = source["native_report"]["randomization"]
    if config["grasp_counts"] != [9, 1, 9, 1] or source["actor_resume_step"] is None:
        raise ValueError("Expected a recorded 9+1 first-column handoff")
    MAX_PHASE_STEPS["close"] = 65
    MAX_PHASE_STEPS["approach"] = args.approach_budget
    actor = SecondColumnReplay(source)
    benchmark = make_cookie_benchmark(
        "2x10", profile=config["profile"], source_column=str(config["source_column"]),
        first_grasp=9, prompt_style=config["prompt_style"], max_steps=3200,
    )
    env = benchmark.create_env(render_cameras=False)
    try:
        result = benchmark.run_episode(actor, source["seed"], env=env)
        target = sorted(actor.target_ids())
    finally:
        env.close()
    nine, one = actor.nine, actor.one
    proof = {
        "seed": source["seed"], "source_goal_geometry": "oracle_reset_cookie_centers",
        "target_pose_geometry": "original_camera_prediction", "source_rollout": str(args.source),
        "fork": actor.fork, "steps": result.steps, "native_success": result.success,
        "target_ids": target, "source_count": result.cookies_in_source,
        "first_prior_loss": actor.first_prior_loss, "after_third_grasp": actor.nine_result,
        "approach": {"step_limit": args.approach_budget, "peak_pad_force_n": actor.approach_peak_force_n,
                     "last_wrist_xyz": actor.approach_last_wrist, "goal_xyz": actor.nine_goal.tolist()},
        "third_grasp": nine.pick.geometry.events, "third_handoffs": nine.handoffs,
        "third_failure": nine.failure or (nine.deposit.failure if nine.deposit else None),
        "fourth_grasp": one.grasp.events if one else None,
        "fourth_failure": (one.failure or (one.second_deposit.failure if one.second_deposit else None)) if one else None,
    }
    args.output.write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
