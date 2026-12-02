"""Test proprioceptive full-column placement on the advanced 2×5 learner fork."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from geometry_deposit_2x10 import FirstDepositServo
from record_native_success import NativeSuccessReplay


class FullColumnDeposit(FirstDepositServo):
    def __init__(self, env, target_pose, observation, column):
        super().__init__(env, target_pose, 5, observation)
        x_positions, row_counts = np.unique(
            np.asarray(env.config.cookie_transfer.target_slots_local_m)[:, 0], return_counts=True,
        )
        if len(row_counts) != 2 or np.any(row_counts != 5):
            raise ValueError("Full-column deposit expects two target columns of five rows")
        prior = self.target_column
        bias = (0.005, 0.003)
        shift_x = x_positions[column] + bias[column] - x_positions[prior] - bias[prior]
        yaw = target_pose[2]
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        shift = np.array([shift_x * cos_yaw - 0.004 * sin_yaw,
                          shift_x * sin_yaw + 0.004 * cos_yaw, 0])
        self.place += shift
        self.above += shift
        self.retreat += shift
        self.target_column = column


class FullColumnReplay(NativeSuccessReplay):
    def __init__(self, report, handoff, pose, column):
        super().__init__(report["trace"], report["seed"])
        self.handoff = handoff
        self.trigger = handoff["step"]
        self.pose = pose
        self.column = column
        self.deposit = None

    @property
    def finished(self):
        return self.deposit is not None and self.deposit.finished

    def act(self, observation, task=""):
        if self.step < self.trigger:
            return super().act(observation, task)
        if self.deposit is None:
            expected = self.rows[self.step]
            wrist = observation["observation.eef_pose"][:3]
            jaw = observation["observation.state"][7]
            cookie_ids = self.handoff["source_payload_ids"]
            positions = self.env.cookie_positions[cookie_ids]
            if (np.max(np.abs(wrist - np.asarray(expected["wrist_xyz"]))) > 1e-5
                    or abs(float(jaw) - expected["opening"]) > 5e-5
                    or not np.allclose(positions, self.handoff["payload_positions_m"], rtol=0, atol=1e-6)):
                raise ValueError("Advanced fork differs from the verified five-cookie hold")
            self.deposit = FullColumnDeposit(self.env, self.pose, observation, self.column)
        self.step += 1
        return self.deposit.act(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("column", type=int, choices=(0, 1))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    report_path = folder / "first-grasp-geometry-screen/688203-geometry.json"
    reference = json.loads(report_path.read_text())
    handoff = json.loads((folder / f"first-deposit-probe/column-{args.column}.json").read_text())["handoff"]
    scene = reference["native_report"]["randomization"]
    w, x, y, z = scene["target_bin_quaternion"]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    target_pose = [*scene["target_bin_position"][:2], yaw]
    actor = FullColumnReplay(reference, handoff, target_pose, args.column)
    runner = make_cookie_benchmark(
        "2x5", profile=scene["profile"], source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], max_steps=500,
    )
    env = runner.create_env(render_cameras=False)
    try:
        score = runner.run_episode(actor, reference["seed"], env=env)
        target_ids = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    proof = {
        "seed": reference["seed"], "column": args.column, "handoff_step": handoff["step"], "steps": score.steps,
        "target_box_pose_source": "native_oracle_diagnostic", "terminal_ids": target_ids,
        "terminal_source_count": score.cookies_in_source, "controller_failure": actor.deposit.failure,
        "phase_transitions": actor.deposit.transitions, "trace": actor.deposit.trace,
    }
    args.output.write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
