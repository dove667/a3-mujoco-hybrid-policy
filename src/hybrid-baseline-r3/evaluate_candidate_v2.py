"""Evaluate the integrated policy with the validated two-cookie visual route."""

import json

import evaluate_integrated as evaluation
from evaluate_cross_column import CrossColumnVisual
from instruction_policy import resolve_instruction


class CandidateV2(evaluation.IntegratedPolicy):
    def reset(self, context):
        if resolve_instruction(context.task) == ("2x10", 1, 2):
            self.policy = CrossColumnVisual(context)
            print(json.dumps({"event": "two_cookie_visual_route"}), flush=True)
        else:
            super().reset(context)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = CandidateV2
    evaluation.main()
