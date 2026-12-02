"""Evaluate source regrasp FiLM after a sensor-only trigger from an ordinary reset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from action_regrasp_policy import ActionRegraspPolicy
from egl_device_index import pin_egl_device
from natural_source_gate import NaturalSourceGate
from prefix_policy import PrefixPolicy


class SourceRecovery:
    action_mode = "joint_position"
    finished = False

    def __init__(self, actor, adapter, geometry=None, estimator=None, assist_stage="second", task_name="2x5"):
        self.actor = actor
        self.adapter = adapter
        self.geometry = geometry
        self.estimator = estimator
        self.assist_stage = assist_stage
        self.task_name = task_name

    def bind_env(self, env):
        self.env = env
        if self.geometry is not None:
            self.geometry.bind_env(env)
    def reset(self, context):
        if self.geometry is not None:
            self.geometry.reset(context)
        else:
            self.actor.reset(context)
        self.gate = NaturalSourceGate()
        self.trigger_step = None
        self.control_step = 0
        self.trace = []
        self.goal = None
        self.grasp_attempts = []
        self.first_count = 5
        if self.task_name == "2x10":
            from plan_adapter import first_grasp_from_instruction

            self.first_count = first_grasp_from_instruction(context.task) or 10
        if self.geometry is not None and self.assist_stage == "first":
            self.geometry.set_load(self.first_count)

    def act(self, observation, task=""):
        step = self.control_step
        self.control_step += 1
        if step == 0 and self.estimator is not None:
            self.estimator.observe_reset(observation)
        ready = self.gate.observe(observation, step)
        first = self.assist_stage == "first" or (self.assist_stage == "both" and not self.grasp_attempts)
        if first:
            _, y, z = observation["observation.eef_pose"][:3]
            ready = (step <= 150 and self.gate.release_step is None and y >= 0.210 and z >= 0.818
                     and observation["observation.state"][7] >= 0.58
                     and max(observation["observation.force"][12:14]) < 0.30)
        second_attempt = (
            self.assist_stage == "both" and len(self.grasp_attempts) == 1
            and self.geometry is not None and self.geometry.phase == "learned"
        )
        if ready and (self.trigger_step is None or second_attempt):
            if self.trigger_step is None:
                self.trigger_step = step
            if self.geometry is not None:
                self.goal = (self.estimator.first_group(self.first_count) if first
                             else self.estimator.predict(observation))
                self.geometry.reset_grasp()
                start_event = len(self.geometry.events)
                self.geometry.set_goal(self.goal["goal_xyz_m"])
                self.grasp_attempts.append({"step": step, "stage": "first" if first else "second",
                                            "event_index": start_event, "visual_goal": self.goal})
            use_geometry = self.goal is not None and self.goal["goal_xyz_m"] is not None
            if self.adapter is not None or use_geometry:
                self.actor.model._action_queue.clear()
                self.actor.step = 0
        if self.geometry is not None and self.trigger_step is not None:
            action = self.geometry.act(observation, task)
        elif self.adapter is not None and self.trigger_step is not None:
            action = self.adapter.act(observation, task)
        else:
            action = self.actor.act(observation, task)
        self.trace.append({
            "step": step,
            "wrist_xyz": observation["observation.eef_pose"][:3].tolist(),
            "opening": float(observation["observation.state"][7]),
            "pads_n": observation["observation.force"][12:14].tolist(),
            "action": action.tolist(),
        })
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--geometry", type=Path, help="Source occupancy weights")
    parser.add_argument("--variant", choices=("nominal", "fast", "refine"), default="nominal")
    parser.add_argument("--assist-stage", choices=("first", "second", "both"), default="second")
    parser.add_argument("--task", choices=("2x5", "2x10"), default="2x5")
    parser.add_argument("--first-grasp", type=int, choices=range(10))
    parser.add_argument("--source-pose-weights", type=Path)
    args = parser.parse_args()
    if args.task == "2x10" and (args.assist_stage != "first" or args.first_grasp is None):
        parser.error("2×10 currently uses the explicit first-grasp instruction")
    if args.task == "2x10" and args.geometry and not args.source_pose_weights:
        parser.error("2×10 visual geometry requires a task-calibrated reset-pose head")
    if args.task == "2x5" and args.first_grasp is not None:
        parser.error("--first-grasp applies to 2×10")
    if args.assist_stage == "both" and (args.task != "2x5" or not args.geometry):
        parser.error("Both-stage assistance currently requires 2×5 visual geometry")
    if args.assist_stage == "first" and args.weights:
        parser.error("The second-grasp action adapter does not target the first grasp")
    if args.geometry and args.weights:
        parser.error("Choose learned action FiLM or visual geometry assistance")
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "training-sft-dagger-expanded-19000/step-019000.pt"
    renderer = pin_egl_device()
    actor = PrefixPolicy(checkpoint, args.task, 8, args.seed)
    adapter = ActionRegraspPolicy(actor, args.weights, checkpoint, 0, args.seed) if args.weights else None
    geometry = None
    estimator = None
    if args.geometry:
        from geometry_grasp_policy import GeometryGraspPolicy
        from visual_regrasp_goal import VisualRegraspGoal

        pose_weights = args.source_pose_weights or root / "source-group-probe/model.pt"
        estimator = VisualRegraspGoal(args.geometry, pose_weights, actor.device)
        geometry = GeometryGraspPolicy(actor, args.variant)
    policy = SourceRecovery(actor, adapter, geometry, estimator, args.assist_stage, args.task)
    native_budget = 500 if args.task == "2x5" else 3200
    benchmark = make_cookie_benchmark(args.task, profile=args.profile, source_column="1",
                                      first_grasp=args.first_grasp, max_steps=native_budget)
    env = benchmark.create_env(render_cameras=True)
    try:
        score = benchmark.run_episode(policy, args.seed, env=env)
    finally:
        env.close()
    result = {"seed": args.seed, "task": args.task, "requested_first_load": policy.first_count,
              "renderer": renderer, "native_report": asdict(score),
              "weights": str(args.weights) if args.weights else None,
              "observed_release_step": policy.gate.release_step, "trigger_step": policy.trigger_step,
              "assist_stage": args.assist_stage, "visual_goal": policy.goal,
              "grasp_attempts": policy.grasp_attempts,
              "geometry_events": geometry.events if geometry else [],
              "trace": policy.trace}
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
