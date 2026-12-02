"""Test the one-cookie complement without disturbing a verified nine-cookie deposit."""

import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import ComplementaryBatchController, HoldCommands
from geometry_deposit_2x10 import FirstDepositServo
from geometry_grasp_policy import MAX_PHASE_STEPS, GeometryGraspPolicy
from probe_nine_deposit import NineThenDeposit


class SingleCookieGrasp(GeometryGraspPolicy):
    def act(self, observation, task=""):
        if self.phase != "close":
            return super().act(observation, task)
        self.step += 1
        self.phase_step += 1
        force = observation["observation.force"][12:14]
        if self.phase_step > 65 or max(force) > 18.0:
            self.advance("learned", "single_cookie_close_limit")
            return self.actor.act(observation, task)
        jaw = float(observation["observation.state"][7])
        seated = min(force) >= 0.30 and jaw <= 0.026
        self.stable = self.stable + 1 if seated else 0
        if self.stable >= 3:
            self.advance("learned", "bilateral_contact_in_secure_jaw_range")
            return self.actor.act(observation, task)
        self.jaw_command = max(0.0, self.jaw_command - 0.004)
        action, _ = self.cartesian_action(self.goal, observation, 0.0008)
        return action


class LastRowDeposit(FirstDepositServo):
    def __init__(self, env, target_pose, observation):
        super().__init__(env, target_pose, 1, observation)
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        x = np.unique(slots[:, 0])[self.target_column]
        rows = slots[np.isclose(slots[:, 0], x), 1]
        yaw = target_pose[2]
        shift = (rows[-1] - rows[0] + 0.008) * np.array([-np.sin(yaw), np.cos(yaw), 0])
        if self.target_column == 1:
            shift -= 0.002 * np.array([np.cos(yaw), np.sin(yaw), 0])
        self.place += shift
        self.above += shift
        self.retreat += shift


class LastCookieController(ComplementaryBatchController):
    def __init__(self, env, first_goal, yaw, target_pose, start_step):
        super().__init__(env, first_goal, yaw, target_pose, start_step)
        self.grasp = SingleCookieGrasp(HoldCommands(env), "fast")
        self.grasp.bind_env(env)
        self.grasp.set_load(1)
        self.grasp.events = []
        self.grasp.reset_grasp()
        self.grasp.set_goal(self.second_goal)

    def carry(self, observation):
        command = super().carry(observation)
        if self.second_deposit is not None:
            self.second_deposit = LastRowDeposit(self.env, self.target_pose, observation)
        return command


class NinePlusOneProbe(NineThenDeposit):
    def __init__(self, source_goal, target_pose, yaw, expected):
        super().__init__(source_goal, target_pose)
        self.source_goal = source_goal
        self.source_yaw = yaw
        self.expected = expected
        self.last_cookie = None
        self.last_cookie_start = None
        self.first_prior_loss = None

    @property
    def finished(self):
        return self.failure is not None or (self.last_cookie is not None and self.last_cookie.finished)

    def target_ids(self):
        return [i for i in range(self.env.task_config.cookie_count) if self.env.privileged_cookie_in_target(i)]

    def act(self, observation, task=""):
        if self.deposit is None or not self.deposit.finished:
            return super().act(observation, task)
        if self.last_cookie is None:
            if self.deposit.failure or self.step != self.expected["steps"] or self.target_ids() != list(range(9)):
                raise ValueError("The original nine-cookie placement did not reproduce")
            self.last_cookie_start = self.step
            self.last_cookie = LastCookieController(
                self.env, self.source_goal, self.source_yaw, self.target_pose, self.step,
            )
        if self.first_prior_loss is None and not set(range(9)).issubset(self.target_ids()):
            self.first_prior_loss = self.step
        self.step += 1
        return self.last_cookie.act(observation, task)


def main():
    folder = Path(__file__).resolve().parent
    proof = json.loads((folder / "nine-cookie-deposit-probe/result.json").read_text())
    source = json.loads(Path(proof["reference_rollout"]).read_text())
    scene = source["native_report"]["randomization"]
    w, x, y, z = scene["target_bin_quaternion"]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    target_pose = [*scene["target_bin_position"][:2], yaw]
    visual = source["visual_goal"]
    MAX_PHASE_STEPS["close"] = 65
    actor = NinePlusOneProbe(visual["goal_xyz_m"], target_pose, visual["source_pose_xy_yaw"][2], proof)
    runner = make_cookie_benchmark(
        "2x10", profile=scene["profile"], source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], first_grasp=9, max_steps=3200,
    )
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(actor, source["seed"], env=env)
        final = actor.target_ids()
    finally:
        env.close()
    last = actor.last_cookie
    evidence = {
        "seed": source["seed"], "complement_start": actor.last_cookie_start, "steps": result.steps,
        "original_nine_first_loss": actor.first_prior_loss, "terminal_target_ids": final,
        "terminal_source_count": result.cookies_in_source, "grasp_events": last.grasp.events,
        "lift_handoff": last.handoff, "phases": last.transitions, "controller_failure": last.failure,
        "deposit_failure": last.second_deposit.failure if last.second_deposit else None,
    }
    (folder / "last-cookie-after-nine-probe/result.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
