"""Test proprioceptive deposit control at a verified loaded 2×10 fork."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from geometry_deposit_2x10 import FirstDepositServo
from record_native_success import NativeSuccessReplay


class ServoReplay(NativeSuccessReplay):
    def __init__(self, rows, seed, trigger, payload_count, target_pose):
        super().__init__(rows, seed)
        self.trigger = trigger
        self.payload_count = payload_count
        self.target_pose = target_pose
        self.deposit = None

    @property
    def finished(self):
        return self.deposit is not None and self.deposit.finished

    def act(self, observation, task=""):
        if self.step < self.trigger:
            return super().act(observation, task)
        if self.deposit is None:
            captured = self.rows[self.step]
            wrist = observation["observation.eef_pose"][:3]
            if np.max(np.abs(wrist - np.asarray(captured["wrist_xyz"]))) > 1e-5:
                raise ValueError("The physical handoff did not reproduce the learner state")
            if abs(observation["observation.state"][7] - captured["opening"]) > 5e-5:
                raise ValueError("The handoff jaw position differs from the learner state")
            self.deposit = FirstDepositServo(self.env, self.target_pose, self.payload_count, observation)
        self.step += 1
        return self.deposit.act(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual-pose-report", type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.probe.read_text())
    directory = Path(__file__).resolve().parent.parent
    rollout = json.loads((directory / evidence["source_rollout"]).read_text())
    config = rollout["native_report"]["randomization"]
    if args.visual_pose_report:
        target_pose = json.loads(args.visual_pose_report.read_text())["visual_pose_xy_yaw"]
    else:
        w, x, y, z = config["target_bin_quaternion"]
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        target_pose = [*config["target_bin_position"][:2], yaw]
    seed = rollout["seed"]
    runner = make_cookie_benchmark(
        "2x10", profile=config["profile"], source_column=str(config["source_column"]),
        prompt_style=config["prompt_style"], first_grasp=rollout["requested_first_load"], max_steps=3200,
    )
    actor = ServoReplay(
        rollout["trace"], seed, evidence["handoff"]["step"], rollout["requested_first_load"], target_pose,
    )
    env = runner.create_env(render_cameras=False)
    try:
        score = runner.run_episode(actor, seed, env=env)
        terminal_ids = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    result = {
        "seed": seed, "handoff_step": actor.trigger, "steps": score.steps,
        "target_pose_xy_yaw": target_pose, "target_pose_source": "camera" if args.visual_pose_report else "oracle",
        "orig_held_ids": evidence["handoff"]["held_ids"], "terminal_ids": terminal_ids,
        "target_column": actor.deposit.target_column, "place_xyz_m": actor.deposit.place.tolist(),
        "phase_transitions": actor.deposit.transitions, "controller_failure": actor.deposit.failure,
        "servo_trace": actor.deposit.trace,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
