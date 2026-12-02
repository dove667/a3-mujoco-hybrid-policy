"""Supply missing source-view plans to explicit-packet controllers using public inputs."""

import numpy as np
from v10_leaves_17e0363838a9.two5_source1.e_source_view import SourceViewPlanner


class PublicSourceViewBridge:
    """Connect the existing public view planner when its legacy caller omits a plan."""

    def __init__(self, control, vision, emit, *, planner_factory=SourceViewPlanner):
        self.control, self.vision, self.emit = control, vision, emit
        self.factory = planner_factory
        self.planner = None
        self.seen = set()
        self.original_act = control.act
        self.wrapper = self.act
        self.installed = True
        control.act = self.wrapper

    def supply(self, observation, scene):
        control = self.control
        if not hasattr(control, "explicit_packet_adapter"):
            return scene
        if control.stage not in ("SELECT", "SOURCE_OBSERVE"):
            return scene
        if control.stage == "SELECT" and control.phase_steps < 10:
            return scene
        if scene.get("source_observation") is not None:
            return scene
        held = scene.get("held") or {}
        pads = np.asarray(observation.get("observation.force", np.zeros(18)), dtype=float)[12:14]
        if pads.size != 2 or not np.isfinite(pads).all():
            return scene
        if held.get("currently_held") is True or max(pads) > 0.15:
            return scene
        group = scene.get("group") or {}
        needed = (
            control.stage == "SOURCE_OBSERVE"
            or control._e_source_view_required
            or control._source_reassociation_pending is not None
            or float(group.get("confidence", 0) or 0) < 0.15
        )
        if not needed:
            return scene
        if self.planner is None:
            self.planner = self.factory(self.vision)
        cameras = self.vision._robot_cameras(observation)
        cameras["left_wrist"] = self.vision._v6_wrist_camera(cameras["left_wrist"], observation)
        cameras = {
            name: self.vision._adjust_camera(camera, self.vision.camera_adjustments.get(name, np.zeros(7)))
            for name, camera in cameras.items()
        }
        plan = self.planner.plan(observation, cameras, scene, control.perception_request())
        key = (control.batch_index, control.stage, plan.get("view_id"), plan.get("valid"), plan.get("reason"))
        if key not in self.seen:
            self.seen.add(key)
            self.emit({
                "event": "supply_public_source_view",
                "motor": control.total_steps, "batch": control.batch_index,
                "stage": control.stage, "valid": plan.get("valid"),
                "view_id": plan.get("view_id"), "reason": plan.get("reason"),
                "eef_position": plan.get("eef_position"),
                "input_contract": "Public RGB geometry, camera calibration, proprioception and nominal CAD/IK",
            })
        return {**scene, "source_observation": plan}

    def act(self, observation, scene):
        return self.original_act(observation, self.supply(observation, scene))

    def restore(self):
        if not self.installed:
            return
        if self.control.act is not self.wrapper:
            raise ValueError("Another component replaced the source-view hook")
        self.control.act = self.original_act
        self.installed = False
