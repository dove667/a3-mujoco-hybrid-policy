"""Compare complete 2×5 rollouts with one view or an active source view."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from evaluate_active_source_view import SourceViewPolicy
from rank_two_view_source_windows import choose_windows, two_views_agree
from v10_leaves_17e0363838a9.two5_inner.policy import make_policy_b


class PlannedSourceWindows:
    action_mode = "cartesian_delta"

    def __init__(self, output, active_view):
        self.view = SourceViewPolicy(output)
        self.active_view = active_view

    def reset(self, context):
        self.context = context
        self.view.reset(context)
        self.transfer = None
        self.plan = []
        self.finished = False
        self.trace = []

    def select_groups(self):
        evidence = {}
        for view in self.view.modified_views.values():
            for row in view["readings"]:
                if two_views_agree(row):
                    evidence[row["column"], row["start"]] = row
        self.plan = choose_windows(evidence.values(), use_interior=True)

    def start_transfer(self):
        instruction = f"Transfer 10 cookies from source column {self.plan[0]['column']} into the target box."
        self.transfer = make_policy_b()
        self.transfer.reset(replace(self.context, task=instruction))
        controller = self.transfer.controller
        controller.set_budget(500 - len(self.trace))
        for batch, group in enumerate(self.plan):
            controller.batch_ledger[batch]["planned_indices"] = list(group["indices"])
        base_request = controller.perception_request

        def request():
            public_request = base_request()
            index = controller.batch_index
            if index < len(self.plan):
                group = self.plan[index]
                public_request["source_column"] = group["column"]
                public_request["source_start_index"] = group["start"]
            return public_request

        controller.perception_request = request

    def transfer_step(self, observation, task):
        controller = self.transfer.controller
        if controller.batch_index < len(self.plan):
            controller.source_column = self.plan[controller.batch_index]["column"]
        action = self.transfer.act(observation, task)
        self.finished = self.transfer.finished
        return action, self.transfer.phase_name, controller.batch_index

    def act(self, observation, task=""):
        if self.transfer is None:
            if self.active_view:
                action = self.view.act(observation, task)
            else:
                self.view.capture("initial", observation, 0.0)
                self.view.finished = True
                action = np.zeros(14, dtype=float)
                state = observation["observation.state"]
                action[[6, 13]] = 2 * np.asarray([state[7], state[15]]) - 1
            phase, batch = "OBSERVE_SOURCE", None
            if self.view.finished:
                self.select_groups()
                if len(self.plan) == 2:
                    self.start_transfer()
                else:
                    self.finished = True
        else:
            action, phase, batch = self.transfer_step(observation, task)
        self.trace.append({
            "step": len(self.trace), "phase": phase, "batch": batch, "action": action.tolist(),
            "wrist_xyz": observation["observation.eef_pose"][:3].tolist(),
            "opening": float(observation["observation.state"][7]),
        })
        return action

    def close(self):
        if self.transfer is not None:
            self.transfer.close()


class NativeTransitions:
    def __init__(self):
        self.initial_mask = None
        self.transitions = []
        self.last = None

    def add_frame(self, observation, action, info, **kwargs):
        if self.initial_mask is None:
            self.initial_mask = np.asarray(info["cookies_in_source_mask"], dtype=bool)
        count = (int(info["cookies_in_source"]), int(info["cookies_in_target"]))
        if count != self.last:
            self.last = count
            self.transitions.append({"step": int(info["step"]), "source": count[0], "target": count[1]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("initial", "active"))
    parser.add_argument("task", choices=("cross-column", "partial-gaps"))
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    runner = make_cookie_benchmark(args.task, profile=args.profile, prompt_style="task", max_steps=500)
    policy = PlannedSourceWindows(args.output, active_view=args.variant == "active")
    diagnostic = NativeTransitions()
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(OnDemandCameraPolicy(policy, env), args.seed, env=env, diagnostic=diagnostic)
    finally:
        policy.close()
        env.close()
    with (args.output / "report.json").open("x") as stream:
        json.dump({
            "variant": args.variant, "task": args.task, "native_report": asdict(result),
            "chosen_groups": [{"column": group["column"], "start": group["start"],
                               "initial_native_count": int(diagnostic.initial_mask[group["indices"]].sum())}
                              for group in policy.plan],
            "transitions": diagnostic.transitions, "trace": policy.trace,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
