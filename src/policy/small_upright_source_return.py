"""Use an overhead empty-hand route to the second upright source packet."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from small_upright_source_route import SmallUprightSourceRoute
from controllers.two5_inner.observation_path import PathFeasibility, PublicPathIK


def plan_return(control, observation):
    scene = control._scene or {}
    source = scene.get("source_box") or {}
    target_box = scene.get("target_box") or control._target_box_reference or {}
    wrist, rotation = control._snapshot_pose(observation)
    destination = np.asarray(control._high, dtype=float)
    if (source.get("center") is None or target_box.get("center") is None
            or not np.isfinite(np.r_[wrist, destination]).all()
            or np.linalg.norm(destination[:2] - wrist[:2]) < .10):
        return None
    geometry = control.config.cookie_transfer
    opening = float(np.asarray(observation["observation.state"])[7])
    scoped = {**scene, "path_scope": "empty_hand_observation", "target_box": target_box}
    checker = PathFeasibility(control.config)
    ik = PublicPathIK(checker.model, control.config)
    half_x, half_y = geometry.source_bin_half_size_m[:2]
    stock = [{
        "object_id": "source_contents",
        "box_key": "source_box",
        "bounds_local": [
            [-half_x, half_x],
            [-half_y, half_y],
            [geometry.source_floor_z_m, geometry.source_wall_base_z_m + geometry.source_bin_wall_height_m],
        ],
    }]
    for clearance in (.060, .080, .100):
        height = max(wrist[2], destination[2] + clearance)
        nodes = [
            dict(name="rise_before_source_return", position=np.r_[wrist[:2], height],
                 rotation=rotation, opening=opening, carrying=False, box_key="target_box"),
            dict(name="cross_above_source", position=np.r_[destination[:2], height],
                 rotation=control._pick_rotation, opening=opening, carrying=False, box_key="source_box"),
            dict(name="reach_native_source_approach", position=destination,
                 rotation=control._pick_rotation, opening=opening, carrying=False, box_key="source_box"),
        ]
        upper = [{**node, "box_key": "source_box"} for node in nodes[:2]]
        if checker.check_path(observation, nodes, None, scoped, protected_objects=[])["state"] != "feasible":
            continue
        if checker.check_path(observation, upper, None, scoped, protected_objects=stock)["state"] != "feasible":
            continue
        result = ik.check_ik_path(observation, nodes, position_tolerance_m=.0025, rotation_tolerance_rad=.07)
        if result["state"] == "reachable":
            return nodes
    return None


class SmallUprightSourceReturn(SmallUprightSourceRoute):
    native_return_servo = None
    return_reviewed = False

    def act(self, observation, task=""):
        control = self.selection_control
        if self.native_return_servo is not None and control.stage != "APPROACH":
            self.restore_return_servo()
        if (self.upright_route_applied and not self.return_reviewed and control.batch_index == 1
                and control.stage == "APPROACH"):
            self.review_return(control, observation)
        return super().act(observation, task)

    def review_return(self, control, observation):
        self.return_reviewed = True
        report = control.current_report or {}
        if (report.get("attempt") != 1 or control._repairing
                or max(control._touch(observation)) >= .12):
            return
        self.return_waypoints = plan_return(control, observation)
        self.emit_neural({
            "event": "review_small_upright_source_return",
            "waypoints_m": [node["position"].tolist() for node in self.return_waypoints or ()],
        })
        if self.return_waypoints:
            self.return_started = control.total_steps
            self.native_return_servo = control._servo
            control._servo = self.return_servo

    def return_servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.selection_control
        if control.stage != "APPROACH" or not self.return_waypoints:
            return self.native_return_servo(observation, target, rotation, speed, tolerance)
        if max(control._touch(observation)) >= .40 or control.total_steps - self.return_started >= 110:
            self.return_waypoints = []
            control._start_source_recovery("checked overhead return did not remain clear")
            return control._hold(), False
        node = self.return_waypoints[0]
        speed = .010 if node["name"] == "cross_above_source" else .004
        action, reached = self.native_return_servo(observation, node["position"], node["rotation"], speed, tolerance)
        if reached:
            self.return_waypoints.pop(0)
            control._waypoint_reached()
            self.emit_neural({"event": "reach_small_upright_source_return_waypoint", "waypoint": node["name"]})
        return action, reached and not self.return_waypoints

    def restore_return_servo(self):
        if self.native_return_servo is not None:
            self.selection_control._servo = self.native_return_servo
            self.native_return_servo = None

    def reset(self, context):
        self.restore_return_servo()
        self.return_reviewed = False
        super().reset(context)

    def close(self):
        self.restore_return_servo()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallUprightSourceReturn)
