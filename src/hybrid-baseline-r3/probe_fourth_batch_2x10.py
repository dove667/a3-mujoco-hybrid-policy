"""Test the final five-cookie placement after the verified first three transfers."""

import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import HoldCommands, SOURCE_PITCH_M
from complementary_deposit_2x10 import ComplementaryDepositServo
from geometry_grasp_policy import CLEARANCE_M, GeometryGraspPolicy
from probe_third_batch_2x10 import ThirdBatchController, ThreeBatchReplay


class DeepSourceGrasp(GeometryGraspPolicy):
    max_goal_y = 0.400

    def set_goal(self, xyz):
        goal = np.asarray(xyz, dtype=np.float64)
        if (goal.shape != (3,) or not np.isfinite(goal).all()
                or not 0.055 <= goal[0] <= 0.140 or not 0.37 < goal[1] <= self.max_goal_y
                or not 0.755 <= goal[2] <= 0.790):
            raise ValueError("Fourth grasp is outside the calibrated deep source region")
        self.goal = goal
        self.advance("high_approach")

    def act(self, observation, task=""):
        if self.phase != "high_approach":
            return super().act(observation, task)
        self.step += 1
        self.phase_step += 1
        pads = observation["observation.force"][12:14]
        if self.phase_step > 110 or max(pads) > 18.0:
            self.advance("learned", "deep_source_approach_limit")
            return self.actor.act(observation, task)
        point = self.goal + np.array([0, 0, CLEARANCE_M])
        command, reached = self.cartesian_action(point, observation, 0.0045)
        if reached:
            self.advance("preclose")
        return command


class OtherColumnComplement(ComplementaryDepositServo):
    def __init__(self, env, target_pose, observation):
        super().__init__(env, target_pose, observation)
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


class FourthBatchController(ThirdBatchController):
    def __init__(self, env, first_goal, yaw, target_pose, start):
        super().__init__(env, first_goal, yaw, target_pose, start)
        self.second_goal += 5 * SOURCE_PITCH_M * np.array([-np.sin(yaw), np.cos(yaw), 0])
        self.grasp = DeepSourceGrasp(HoldCommands(env), "fast")
        self.grasp.bind_env(env)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_goal(self.second_goal)

    def carry(self, observation):
        command = super().carry(observation)
        if self.second_deposit is not None:
            self.second_deposit = OtherColumnComplement(self.env, self.target_pose, observation)
        return command


class FourBatchReplay(ThreeBatchReplay):
    def __init__(self, rollout, trigger, target_pose, verified_second, verified_third):
        super().__init__(rollout, trigger, target_pose, verified_second)
        self.verified_third = verified_third
        self.fourth = None
        self.fourth_start = None
        self.fourth_prior_loss = None

    @property
    def finished(self):
        return self.fourth is not None and self.fourth.finished

    def act(self, observation, task=""):
        if self.third is None or not self.third.finished:
            return super().act(observation, task)
        if self.fourth is None:
            initial_ids = self.current_scored()
            if self.step != self.verified_third["steps"] or initial_ids != self.verified_third["terminal_ids"]:
                raise ValueError("Fourth transfer did not reproduce the first fifteen placements")
            self.fourth_start = self.step
            self.fourth = FourthBatchController(
                self.env, self.first_visual_goal["goal_xyz_m"], self.first_visual_goal["source_pose_xy_yaw"][2],
                self.target_pose, self.step,
            )
        if self.fourth_prior_loss is None and not set(self.verified_third["terminal_ids"]).issubset(self.current_scored()):
            self.fourth_prior_loss = self.step
        self.step += 1
        return self.fourth.act(observation, task)


def main():
    folder = Path(__file__).resolve().parent
    two = json.loads((folder / "complementary-batch-2x10-probe/controller-verification.json").read_text())
    three = json.loads((folder / "third-batch-2x10-probe/result.json").read_text())
    probe = json.loads((folder / "first-deposit-2x10-probe/688301.json").read_text())
    target = json.loads((folder / "visual-target-2x10-probe/688301.json").read_text())
    source = json.loads((folder.parent / probe["source_rollout"]).read_text())
    config = source["native_report"]["randomization"]
    runner = make_cookie_benchmark(
        "2x10", profile=config["profile"], source_column=str(config["source_column"]),
        prompt_style=config["prompt_style"], first_grasp=5, max_steps=3200,
    )
    actor = FourBatchReplay(source, probe["handoff"]["step"], target["visual_pose_xy_yaw"], two, three)
    env = runner.create_env(render_cameras=False)
    try:
        outcome = runner.run_episode(actor, source["seed"], env=env)
        final = actor.current_scored()
        columns = env.target_column_counts(tuple(i in final for i in range(env.task_config.cookie_count)))
    finally:
        env.close()
    fourth = actor.fourth
    proof = {
        "seed": source["seed"], "fourth_start": actor.fourth_start, "fourth_pinch_goal_m": fourth.second_goal.tolist(),
        "first_fifteen_first_loss": actor.fourth_prior_loss,
        "fourth_payload": sorted(set(final) - set(three["terminal_ids"])), "terminal_ids": final,
        "target_column_counts": columns, "source_count": outcome.cookies_in_source, "steps": outcome.steps,
        "native_success": outcome.success, "native_failure_reason": outcome.failure_reason,
        "grasp_events": fourth.grasp.events, "transitions": fourth.transitions, "program_failure": fourth.failure,
        "deposit_failure": fourth.second_deposit.failure if fourth.second_deposit else None,
    }
    (folder / "fourth-batch-2x10-probe/result.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
