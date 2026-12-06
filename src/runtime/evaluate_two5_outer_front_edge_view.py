"""Acquire a source-edge view before repeating an incomplete outer-column scan."""

import json

import numpy as np

from evaluate_two5_outer_empty_return_speed import FasterEmptyReturnHybrid


class FrontEdgeView:
    def __init__(self, controller):
        self.controller = controller
        self.original_target = controller._source_observation_target
        self.original_servo = controller._servo
        self.attempted_batches = set()
        self.raise_pose = None
        self.destination = None

    def choose(self, scene):
        original = self.original_target(scene)
        controller = self.controller
        batch = controller.batch_index
        frontier = scene.get("source_frontier") or {}
        source = scene.get("source_box") or {}
        if (
            original is None or batch == 0 or batch in self.attempted_batches
            or controller.remaining_steps < 80 or controller.stage != "SELECT"
            or frontier.get("state") != "noncontiguous"
            or not frontier.get("geometry_valid") or not frontier.get("requires_wrist_view")
            or not 2 <= int(frontier.get("selected_count") or 0) < controller.count
            or float(frontier.get("confidence") or 0) < 0.6
            or source.get("yaw") is None
            or max(controller._touch(controller._obs)) >= 0.12
        ):
            return original

        wrist, rotation = controller._snapshot_pose(controller._obs)
        if (not 0.795 <= wrist[2] <= 0.850
                or np.linalg.norm(wrist[:2] - original[0][:2]) > 0.045):
            return original

        self.attempted_batches.add(batch)
        yaw = float(source["yaw"])
        if not np.isfinite(yaw):
            return original
        row = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        raised = wrist + [0.0, 0.0, 0.018]
        destination = raised - 0.015 * row
        path = controller._f_planner.check_ik_path(controller._obs, [
            {"name": label, "position": position, "rotation": rotation}
            for label, position in (("current", wrist), ("raised", raised), ("front_edge", destination))
        ])
        if path["state"] != "reachable":
            return original

        self.raise_pose = raised
        self.destination = destination
        controller._source_observe_basis = {
            **controller._source_observe_basis,
            "kind": "front_edge_reobservation",
            "view_position": destination.tolist(),
        }
        print(json.dumps({"event": "source_front_edge_view", "step": controller.total_steps,
                          "batch": batch, "position_m": destination.tolist()}), flush=True)
        return destination, rotation

    def move(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        controller = self.controller
        if controller.stage != "SOURCE_OBSERVE" or target is not self.destination:
            return self.original_servo(observation, target, rotation, speed, tolerance)
        if max(controller._touch(observation)) >= 0.12:
            self.raise_pose = self.destination = None
            controller._start_source_recovery("contact during source-edge reobservation", carrying=False)
            return controller._hold(), False
        if self.raise_pose is not None:
            action, reached = self.original_servo(observation, self.raise_pose, rotation, 0.003, tolerance)
            if reached:
                self.raise_pose = None
            return action, False
        action, reached = self.original_servo(observation, target, rotation, 0.003, tolerance)
        if reached:
            self.destination = None
        return action, reached


class FrontEdgeViewHybrid(FasterEmptyReturnHybrid):
    def reset(self, context):
        super().reset(context)
        if self.view_search is not None:
            controller = self.view_search.controller
            view = FrontEdgeView(controller)
            controller._source_observation_target = view.choose
            controller._servo = view.move
