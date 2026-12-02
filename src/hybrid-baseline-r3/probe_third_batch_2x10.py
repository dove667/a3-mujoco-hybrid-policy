"""Measure a third controlled transfer into the unused target column."""

import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import SOURCE_PITCH_M, ComplementaryBatchController
from geometry_deposit_2x10 import FirstDepositServo
from verify_complementary_controller import SharedControllerReplay


class OtherColumnFirstDeposit(FirstDepositServo):
    def __init__(self, env, target_pose, observation):
        super().__init__(env, target_pose, 5, observation)
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        columns = np.unique(slots[:, 0])
        prior, other = self.target_column, 1 - self.target_column
        bias = (0.005, 0.003)
        displacement = columns[other] + bias[other] - columns[prior] - bias[prior]
        yaw = target_pose[2]
        shift = displacement * np.array([np.cos(yaw), np.sin(yaw), 0])
        self.place += shift
        self.above += shift
        self.retreat += shift
        self.target_column = other


class ThirdBatchController(ComplementaryBatchController):
    def __init__(self, env, first_goal, yaw, target_pose, start_step):
        stride = 5 * SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0])
        super().__init__(env, np.asarray(first_goal) + stride, yaw, target_pose, start_step)

    def carry(self, observation):
        action = super().carry(observation)
        if self.second_deposit is not None:
            self.second_deposit = OtherColumnFirstDeposit(self.env, self.target_pose, observation)
        return action


class ThreeBatchReplay(SharedControllerReplay):
    def __init__(self, rollout, trigger, target_pose, verified_second):
        super().__init__(rollout, trigger, target_pose)
        self.prior = verified_second["terminal_ids"]
        self.verified_second = verified_second
        self.third = None
        self.third_start = None
        self.first_prior_loss = None

    @property
    def finished(self):
        return self.third is not None and self.third.finished

    def current_scored(self):
        env = self.env
        return [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]

    def act(self, observation, task=""):
        if self.next_batch is None or not self.next_batch.finished:
            return super().act(observation, task)
        if self.third is None:
            if self.step != self.verified_second["steps"] or self.current_scored() != self.prior:
                raise ValueError("Two-column test did not reproduce the verified first ten")
            self.third_start = self.step
            self.third = ThirdBatchController(
                self.env, self.first_visual_goal["goal_xyz_m"], self.first_visual_goal["source_pose_xy_yaw"][2],
                self.target_pose, self.step,
            )
        if self.first_prior_loss is None and not set(self.prior).issubset(self.current_scored()):
            self.first_prior_loss = self.step
        self.step += 1
        return self.third.act(observation, task)


def main():
    folder = Path(__file__).resolve().parent
    two = json.loads((folder / "complementary-batch-2x10-probe/controller-verification.json").read_text())
    probe = json.loads((folder / "first-deposit-2x10-probe/688301.json").read_text())
    target = json.loads((folder / "visual-target-2x10-probe/688301.json").read_text())
    source = json.loads((folder.parent / probe["source_rollout"]).read_text())
    config = source["native_report"]["randomization"]
    runner = make_cookie_benchmark(
        "2x10", profile=config["profile"], source_column=str(config["source_column"]),
        prompt_style=config["prompt_style"], first_grasp=5, max_steps=3200,
    )
    actor = ThreeBatchReplay(source, probe["handoff"]["step"], target["visual_pose_xy_yaw"], two)
    env = runner.create_env(render_cameras=False)
    try:
        outcome = runner.run_episode(actor, source["seed"], env=env)
        final = actor.current_scored()
        columns = env.target_column_counts(tuple(i in final for i in range(env.task_config.cookie_count)))
    finally:
        env.close()
    third = actor.third
    proof = {
        "seed": source["seed"], "third_start": actor.third_start, "third_pinch_goal_m": third.second_goal.tolist(),
        "first_ten_retained": sorted(set(actor.prior) & set(final)), "first_ten_first_loss_step": actor.first_prior_loss,
        "third_payload": sorted(set(final) - set(actor.prior)), "terminal_ids": final,
        "target_column_counts": columns, "source_count": outcome.cookies_in_source, "steps": outcome.steps,
        "grasp_events": third.grasp.events, "transitions": third.transitions, "program_failure": third.failure,
        "deposit_failure": third.second_deposit.failure if third.second_deposit else None,
    }
    (folder / "third-batch-2x10-probe/result.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
