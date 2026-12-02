"""Measure whether correcting a small source-center bias restores a native nine-cookie lift."""

import argparse
import json
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from geometry_grasp_policy import MAX_PHASE_STEPS, GeometryGraspPolicy


class LoadedGraspProbe:
    action_mode = "joint_position"

    def __init__(self, goal, variant):
        self.goal = np.asarray(goal)
        self.geometry = GeometryGraspPolicy(self, variant)
        self.geometry.set_load(9)

    def bind_env(self, env):
        self.env = env
        self.geometry.bind_env(env)

    def reset(self, _context):
        self.geometry.events = []
        self.geometry.reset_grasp()
        self.geometry.set_goal(self.goal)
        self.lift_goal = None
        self.finished = False
        self.high_steps = 0
        self.lift_step = 0
        self.last_force = None

    def act(self, observation, task=""):
        self.wrist = np.asarray(observation["observation.eef_pose"][:3])
        if self.geometry.phase != "learned":
            # The servo calls its fallback on the same step that it exits the grasp.
            return self.geometry.act(observation, task)
        if self.geometry.events[-1]["reason"] != "bilateral_contact_in_secure_jaw_range":
            self.finished = True
            return self.env.last_applied_action.copy()
        pose = observation["observation.eef_pose"]
        if self.lift_goal is None:
            self.lift_goal = np.asarray(pose[:3], dtype=np.float64) + [0, 0, 0.070]
        self.last_force = observation["observation.force"][12:14].tolist()
        action, reached = self.geometry.cartesian_action(self.lift_goal, observation, 0.0012)
        self.high_steps = self.high_steps + 1 if reached else 0
        self.lift_step += 1
        self.finished = self.high_steps >= 8 or self.lift_step >= 140
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("visual", "centered", "refine"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--insert-opening", type=float)
    parser.add_argument("--close-budget", type=int, default=45)
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "first-grasp-geometry-2x10-screen/688302-geometry.json"
    source = json.loads(path.read_text())
    draw = source["native_report"]["randomization"]
    target = source["visual_goal"]
    ids = target["group"]
    positions = np.asarray(draw["cookie_positions"])[ids]
    reference_xy = positions[:, :2].mean(axis=0)
    goal = target["goal_xyz_m"].copy()
    if args.arm == "centered":
        goal[:2] = reference_xy.tolist()
    probe = LoadedGraspProbe(goal, "refine" if args.arm == "refine" else "nominal")
    if args.insert_opening is not None:
        if not probe.geometry.secure_opening < args.insert_opening <= 1:
            raise ValueError("Expected a feasible approach opening for nine cookies")
        probe.geometry.insert_opening = args.insert_opening
    if not 45 <= args.close_budget <= 80:
        raise ValueError("Close budget must be between 45 and 80 steps")
    MAX_PHASE_STEPS["close"] = args.close_budget
    runner = make_cookie_benchmark(
        "2x10", profile=draw["profile"], source_column=str(draw["source_column"]),
        prompt_style=draw["prompt_style"], first_grasp=9, max_steps=3200,
    )
    env = runner.create_env(render_cameras=False)
    try:
        outcome = runner.run_episode(probe, source["seed"], env=env)
        wrist = probe.wrist
        final = env.cookie_positions
        near_and_high = np.flatnonzero(
            (final[:, 2] >= 0.800) & (np.linalg.norm(final - wrist, axis=1) <= 0.130)
        ).tolist()
        ids_outside_source = [i for i in range(len(final)) if not env.privileged_cookie_in_source(i)]
    finally:
        env.close()
    evidence = {
        "arm": args.arm, "seed": source["seed"], "expected_ids": ids, "goal_xyz_m": goal,
        "reset_group_mean_xy_m": reference_xy.tolist(), "lifted_ids": near_and_high,
        "outside_source_ids": ids_outside_source, "phases": probe.geometry.events,
        "lift_steps": probe.lift_step, "last_pad_force_n": probe.last_force,
        "insert_opening": probe.geometry.insert_opening, "close_budget": args.close_budget,
        "steps": outcome.steps, "source_rollout": str(path),
    }
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
