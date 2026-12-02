"""Test whether the calibrated nine-cookie grasp can transfer its complete load."""

import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from geometry_deposit_2x10 import FirstDepositServo
from geometry_grasp_policy import MAX_PHASE_STEPS
from probe_nine_cookie_grasp import LoadedGraspProbe


class NineThenDeposit:
    action_mode = "joint_position"

    def __init__(self, source_goal, target_pose):
        self.pick = LoadedGraspProbe(source_goal, "nominal")
        self.pick.geometry.insert_opening = 0.861
        self.target_pose = target_pose

    def bind_env(self, env):
        self.env = env
        self.pick.bind_env(env)

    def reset(self, context):
        self.pick.reset(context)
        self.step = 0
        self.carry_steps = 0
        self.no_contact_steps = 0
        self.deposit = None
        self.failure = None
        self.handoffs = []

    @property
    def finished(self):
        return self.failure is not None or (self.deposit is not None and self.deposit.finished)

    def measure_handoff(self, observation, phase):
        wrist = observation["observation.eef_pose"][:3]
        positions = self.env.cookie_positions
        ids = np.flatnonzero((positions[:, 2] >= 0.800)
                            & (np.linalg.norm(positions - wrist, axis=1) < 0.13)).tolist()
        self.handoffs.append({
            "step": self.step, "phase": phase, "wrist": wrist.tolist(), "held_ids": ids,
            "force_n": observation["observation.force"][12:14].tolist(),
            "opening": float(observation["observation.state"][7]),
        })

    def act(self, observation, task=""):
        self.step += 1
        if not self.pick.finished:
            command = self.pick.act(observation, task)
            if self.pick.finished:
                if self.pick.geometry.events[-1]["reason"] != "bilateral_contact_in_secure_jaw_range":
                    self.failure = self.pick.geometry.events[-1]["reason"]
                else:
                    self.measure_handoff(observation, "lifted")
            return command
        if self.deposit is not None:
            return self.deposit.act(observation)
        self.carry_steps += 1
        pads = observation["observation.force"][12:14]
        self.no_contact_steps = self.no_contact_steps + 1 if min(pads) < 0.20 else 0
        if self.no_contact_steps >= 4 or self.carry_steps >= 120:
            self.failure = "carrying contact or duration limit"
            return self.env.last_applied_action.copy()
        point = np.array([self.target_pose[0] + 0.030, 0.170, 0.846])
        action, reached = self.pick.geometry.cartesian_action(point, observation, 0.004)
        if reached:
            self.measure_handoff(observation, "ready_to_place")
            self.deposit = FirstDepositServo(self.env, self.target_pose, 9, observation)
        return action


def main():
    root = Path(__file__).resolve().parent
    file = root / "first-grasp-geometry-2x10-screen/688302-geometry.json"
    reference = json.loads(file.read_text())
    scene = reference["native_report"]["randomization"]
    w, x, y, z = scene["target_bin_quaternion"]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    target_pose = [*scene["target_bin_position"][:2], yaw]
    MAX_PHASE_STEPS["close"] = 65
    actor = NineThenDeposit(reference["visual_goal"]["goal_xyz_m"], target_pose)
    runner = make_cookie_benchmark(
        "2x10", profile=scene["profile"], source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], first_grasp=9, max_steps=3200,
    )
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(actor, reference["seed"], env=env)
        terminal = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    if result.randomization["cookie_positions"] != scene["cookie_positions"]:
        raise ValueError("The placement probe used a different reset scene")
    evidence = {
        "seed": reference["seed"], "target_pose_source": "native_oracle_diagnostic",
        "source_pose_source": "camera_reset_prediction", "steps": result.steps,
        "handoffs": actor.handoffs, "terminal_ids": terminal, "terminal_source_count": result.cookies_in_source,
        "source_grasp_events": actor.pick.geometry.events, "program_failure": actor.failure,
        "placement": {"failure": actor.deposit.failure, "transitions": actor.deposit.transitions,
                      "trace": actor.deposit.trace} if actor.deposit else None,
        "reference_rollout": str(file),
    }
    (root / "nine-cookie-deposit-probe/result.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
