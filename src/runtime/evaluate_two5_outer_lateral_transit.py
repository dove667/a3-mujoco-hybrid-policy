"""Use a laterally offset carry waypoint after the direct path fails."""

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluate_two5_outer_view_diversity import OuterViewDiversity


class LateralTransit:
    waypoint_name = "carry_lateral_midpoint"
    lateral_offset_m = 0.020

    def __init__(self, controller):
        self.controller = controller
        self.planner = controller._f_planner
        self.direct_search = self.planner.search
        self.direct_waypoints = self.planner.waypoints
        self.servo = controller._servo
        self.midpoint = None

    def with_midpoint(self, controller, observation, scene, group, geometry):
        path = self.direct_waypoints(controller, observation, scene, group, geometry)
        index = next(i for i, point in enumerate(path) if point["name"] == "lift_high")
        start, end = path[index:index + 2]
        displacement = end["position"] - start["position"]
        normal = np.array([-displacement[1], displacement[0], 0.0])
        normal_length = float(np.linalg.norm(normal))
        if normal_length < 1e-6:
            return path

        rotations = Rotation.from_matrix([start["rotation"], end["rotation"]])
        midpoint = {
            **end,
            "name": self.waypoint_name,
            "position": (start["position"] + end["position"]) / 2 - self.lateral_offset_m * normal / normal_length,
            "rotation": Slerp([0.0, 1.0], rotations)(0.5).as_matrix(),
        }
        return path[:index + 1] + [midpoint] + path[index + 1:]

    def search(self, controller, observation, scene, group):
        self.midpoint = None
        direct = self.direct_search(controller, observation, scene, group)
        transit_blocked = any(
            candidate["ik"].get("segment") == ["lift_high", "target_high"]
            for candidate in direct["candidates"]
        )
        if (controller.batch_index != 1 or direct["selected"] is not None
                or self.planner.path_checker is None or not transit_blocked):
            return direct

        self.planner.waypoints = self.with_midpoint
        try:
            candidate = self.direct_search(controller, observation, scene, group)
        finally:
            self.planner.waypoints = self.direct_waypoints
        selected = candidate["selected"]
        if selected is None or selected["path_state"] != "feasible":
            return direct
        self.midpoint = next(
            (point for point in selected["waypoints"] if point["name"] == self.waypoint_name),
            None,
        )
        if self.midpoint is None:
            return direct
        print(json.dumps({
            "event": "outer_lateral_midpoint_accepted",
            "step": controller.total_steps,
            "pitch_deg": selected["pitch_deg"],
            "position_m": self.midpoint["position"].tolist(),
        }), flush=True)
        return candidate

    def move(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        if self.controller.batch_index != 1 or self.controller.stage != "TRANSPORT" or self.midpoint is None:
            return self.servo(observation, target, rotation, speed, tolerance)
        action, reached = self.servo(
            observation, self.midpoint["position"], self.midpoint["rotation"], speed, tolerance,
        )
        if reached:
            print(json.dumps({
                "event": "outer_lateral_midpoint_reached", "step": self.controller.total_steps,
            }), flush=True)
            self.midpoint = None
        return action, False


class OuterLateralTransit(OuterViewDiversity):
    def reset(self, context):
        super().reset(context)
        if self.view_search is None:
            return
        controller = self.view_search.controller
        transit = LateralTransit(controller)
        controller._f_planner.search = transit.search
        controller._servo = transit.move
