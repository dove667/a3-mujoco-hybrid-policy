"""Test a higher loaded path in the 2×10 inner-column controller."""

import json

import evaluate_cross_column as evaluation


class InnerCarryClearance(evaluation.CrossColumnVisual):
    def __init__(self, context):
        super().__init__(context)
        self.adjusted_lift = None

    def act(self, observation, task=""):
        controller = self.policy.active.controller
        if (
            self.policy.selected_parent == "two10_inner"
            and controller.stage == "LIFT"
            and controller._high is not self.adjusted_lift
        ):
            self.adjusted_lift = controller._high
            margin_m = .030
            controller._high[2] += margin_m
            controller._clearance += margin_m
            print(json.dumps({
                "event": "raise_loaded_transport", "step": len(self.trace),
                "batch": controller.batch_index, "lift_z_m": float(controller._high[2]),
            }), flush=True)
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.CrossColumnVisual = InnerCarryClearance
    evaluation.main()
