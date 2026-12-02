"""Test public active vision before abandoning an unobserved inner-column source."""

import json

import evaluate_cross_column as evaluation
from evaluate_two10_inner_clearance import InnerCarryClearance
from v10_leaves_17e0363838a9.two5_inner.source_bootstrap import InitialSourceView


class InnerInitialView(InnerCarryClearance):
    def __init__(self, context):
        super().__init__(context)
        self.requested_view = False
        self.view_steps = 0
        self.view_nodes = []

    def act(self, observation, task=""):
        parent = self.policy.active
        controller = parent.controller
        if (
            self.policy.selected_parent == "two10_inner" and not self.requested_view
            and controller.stage == "SELECT" and controller.phase_steps >= 12
            and not any(row["attempts"] for row in controller.batch_ledger)
        ):
            self.requested_view = True
            scene = controller._scene or {}
            plan = InitialSourceView(parent.vision).plan(observation, scene, controller.perception_request())
            if plan.get("valid"):
                self.view_nodes = list(plan["waypoints"])
            print(json.dumps({
                "event": "initial_source_view", "step": len(self.trace),
                "valid": bool(plan.get("valid")), "reason": plan.get("reason"),
                "waypoints": len(self.view_nodes),
            }), flush=True)

        if self.view_nodes:
            node = self.view_nodes[0]
            action, reached = controller._servo(observation, node["position"], node["rotation"], .009)
            controller.total_steps += 1
            self.view_steps += 1
            if reached:
                self.view_nodes.pop(0)
            if self.view_steps >= 90:
                self.view_nodes.clear()
            if not self.view_nodes:
                parent.vision.last_key = None
                controller._advance("SELECT")
            self.trace.append({
                "step": len(self.trace), "phase": "INITIAL_SOURCE_VIEW",
                "wrist_xyz": observation["observation.eef_pose"][:3].tolist(),
                "opening": float(observation["observation.state"][7]),
                "pads_n": observation["observation.force"][12:14].tolist(),
                "action": action.tolist(),
            })
            return action
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.CrossColumnVisual = InnerInitialView
    evaluation.main()
