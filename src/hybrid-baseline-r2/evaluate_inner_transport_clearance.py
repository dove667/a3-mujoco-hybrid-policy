"""Test additional lift and transit clearance in the public inner-column controller."""

import json

import evaluate_cross_column as evaluation


class ElevatedTransport(evaluation.CrossColumnVisual):
    def __init__(self, context):
        super().__init__(context)
        self.last_adjusted_lift = None

    def act(self, observation, task=""):
        controller = self.policy.active.controller
        if (
            self.policy.selected_parent == "two5_inner"
            and controller.stage == "LIFT"
            and controller._high is not self.last_adjusted_lift
        ):
            height_margin_m = .030
            self.last_adjusted_lift = controller._high
            previous = float(controller._high[2])
            controller._high[2] += height_margin_m
            controller._clearance += height_margin_m
            print(json.dumps({
                "event": "inner_transport_clearance",
                "step": len(self.trace),
                "original_lift_z_m": previous,
                "lift_z_m": float(controller._high[2]),
                "transport_clearance_m": float(controller._clearance),
            }), flush=True)
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.CrossColumnVisual = ElevatedTransport
    evaluation.main()
