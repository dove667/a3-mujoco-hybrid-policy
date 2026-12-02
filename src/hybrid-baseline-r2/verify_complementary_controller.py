"""Verify the reusable complementary controller matches the successful native replay."""

import json
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from complementary_batch_controller import ComplementaryBatchController
from probe_geometry_deposit_2x10 import ServoReplay


class SharedControllerReplay(ServoReplay):
    def __init__(self, rollout, trigger, target_pose):
        super().__init__(rollout["trace"], rollout["seed"], trigger, 5, target_pose)
        self.first_visual_goal = rollout["visual_goal"]
        self.next_batch = None

    @property
    def finished(self):
        return self.next_batch is not None and self.next_batch.finished

    def act(self, observation, task=""):
        if self.deposit is None or not self.deposit.finished:
            return super().act(observation, task)
        if self.deposit.failure:
            raise ValueError("Verified first deposit no longer succeeds")
        if self.next_batch is None:
            self.next_batch = ComplementaryBatchController(
                self.env, self.first_visual_goal["goal_xyz_m"], self.first_visual_goal["source_pose_xy_yaw"][2],
                self.target_pose, self.step,
            )
        self.step += 1
        return self.next_batch.act(observation, task)


def main():
    root = Path(__file__).resolve().parent
    output = root / "complementary-batch-2x10-probe"
    expected = json.loads((output / "fast-carry.json").read_text())
    probe = json.loads((root / "first-deposit-2x10-probe/688301.json").read_text())
    target = json.loads((root / "visual-target-2x10-probe/688301.json").read_text())
    rollout = json.loads((root.parent / probe["source_rollout"]).read_text())
    scene = rollout["native_report"]["randomization"]
    benchmark = make_cookie_benchmark(
        "2x10", profile=scene["profile"], source_column=str(scene["source_column"]),
        prompt_style=scene["prompt_style"], first_grasp=5, max_steps=3200,
    )
    policy = SharedControllerReplay(rollout, probe["handoff"]["step"], target["visual_pose_xy_yaw"])
    env = benchmark.create_env(render_cameras=False)
    try:
        result = benchmark.run_episode(policy, rollout["seed"], env=env)
        terminal = [i for i in range(env.task_config.cookie_count) if env.privileged_cookie_in_target(i)]
    finally:
        env.close()
    controller = policy.next_batch
    proof = {
        "seed": rollout["seed"], "terminal_ids": terminal, "steps": result.steps,
        "source_count": result.cookies_in_source, "transitions": controller.transitions,
        "second_lift_handoff": controller.handoff, "program_failure": controller.failure,
    }
    if any(expected[key] != value for key, value in proof.items()):
        raise ValueError(f"Refactored transfer differs from its native receipt: {proof}")
    (output / "controller-verification.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
