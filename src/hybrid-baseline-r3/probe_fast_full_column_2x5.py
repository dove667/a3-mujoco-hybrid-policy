"""Test rate-limited wrist setpoints for faster 2×5 placement."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from audit_advanced_box_pose_2x5 import TargetPoseAblation
from probe_full_column_deposit_2x5 import FullColumnDeposit, FullColumnReplay


class FastFullColumnDeposit(FullColumnDeposit):
    def __init__(self, *args):
        super().__init__(*args)
        self.commanded_position = None

    def advance(self, phase):
        self.commanded_position = None
        super().advance(phase)

    def move(self, observation, target, speed):
        pose = observation["observation.eef_pose"]
        current = np.asarray(pose[:3])
        quaternion = np.asarray(pose[3:7], dtype=np.float64)
        anchor = current if self.commanded_position is None else self.commanded_position
        delta = target - anchor
        desired = anchor + delta * min(1.0, speed / max(np.linalg.norm(delta), 1e-9))
        lead = desired - current
        desired = current + lead * min(1.0, 0.009 / max(np.linalg.norm(lead), 1e-9))
        self.commanded_position = desired
        angular_delta = np.empty(3)
        mujoco.mju_subQuat(angular_delta, self.quaternion, quaternion)
        angle = np.linalg.norm(angular_delta)
        orientation = quaternion.copy()
        mujoco.mju_quatIntegrate(orientation, angular_delta * min(1.0, 0.047 / max(angle, 1e-9)), 1.0)
        action = self.env.last_applied_action.copy()
        action[:7] = self.env.solve_ik(desired, orientation, initial_q=action[:7])
        action[7] = self.opening
        return action, np.linalg.norm(target - current) < 0.0025 and angle < 0.045


class FastReplay(TargetPoseAblation):
    def act(self, observation, task=""):
        if self.step != self.trigger or self.deposit is not None:
            return FullColumnReplay.act(self, observation, task)
        # Validate the first fixture frame using its recorded replay invariants
        # before substituting the faster wrist setpoint controller.
        super().act(observation, task)
        if self.deposit.step != 1:
            raise ValueError("Expected only the initial deposit action before substitution")
        self.deposit = FastFullColumnDeposit(self.env, self.pose, observation, self.column)
        return self.deposit.act(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=(688203, 691111), type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    paths = {
        688203: ("first-grasp-geometry-screen/688203-geometry.json", 177),
        691111: ("visual-full-column-2x5-screen/691111.json", 177),
    }
    relative, trigger = paths[args.seed]
    report = json.loads((folder / relative).read_text())
    scene = report["native_report"]["randomization"]
    w, x, y, z = scene["target_bin_quaternion"]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    pose = [*scene["target_bin_position"][:2], yaw]
    policy = FastReplay(report, {"step": trigger}, pose, 0)
    runner = make_cookie_benchmark(
        "2x5", profile=scene["profile"], source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], max_steps=500,
    )
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(policy, args.seed, env=env)
        ids = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    proof = {
        "seed": args.seed, "steps": result.steps, "target_pose_source": "native_oracle_diagnostic",
        "held_ids": policy.handoff["source_payload_ids"], "terminal_ids": ids,
        "source_count": result.cookies_in_source, "controller_failure": policy.deposit.failure,
        "transitions": policy.deposit.transitions, "source_rollout": relative,
    }
    args.output.write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
