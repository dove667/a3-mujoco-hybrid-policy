"""Use the public visual-force controller for currently unsupported short first grasps."""

import json

import evaluate_native
from evaluate_random_first_grasp import RandomGraspPolicy
from instruction_policy import resolve_instruction
from v10_leaves_17e0363838a9.two10_source1.policy import make_policy_b


class RecordedVisualFallback:
    def __init__(self, context):
        self.policy = make_policy_b()
        self.policy.reset(context)
        self.trace = []

    @property
    def finished(self):
        return self.policy.finished

    def act(self, observation, task=""):
        action = self.policy.act(observation, task)
        self.trace.append({
            "step": len(self.trace), "wrist_xyz": observation["observation.eef_pose"][:3].tolist(),
            "opening": float(observation["observation.state"][7]),
            "pads_n": observation["observation.force"][12:14].tolist(),
            "action": action.tolist(), "phase": self.policy.phase_name,
        })
        return action


class ShortGraspFallbackPolicy(RandomGraspPolicy):
    def reset(self, context):
        task, column, first = resolve_instruction(context.task)
        if task == "2x10" and column == 1 and first in (0, 1):
            self.policy = RecordedVisualFallback(context)
            print(json.dumps({"event": "public_visual_fallback", "first_grasp": first, "seed": context.seed}),
                  flush=True)
        else:
            super().reset(context)


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = ShortGraspFallbackPolicy
    evaluate_native.main()
