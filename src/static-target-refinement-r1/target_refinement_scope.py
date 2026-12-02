"""Apply a public visual refinement after the transport-to-place transition."""

import copy

import numpy as np
from public_target_refinement import StaticTargetRefinement


class TargetRefinementScope:
    """Wrap one controller instance and preserve its current transition action."""

    def __init__(self, control, emit):
        self.control = control
        self.emit = emit
        self.original_act = control.act
        self.batch = None
        self.tracker = StaticTargetRefinement()
        self.confirmation = None
        self.applied = False
        self.installed = True

        def act(observation, scene):
            return self.act(observation, scene)

        self.wrapper = act
        control.act = act

    def act(self, observation, scene):
        control = self.control
        if self.batch != control.batch_index:
            self.batch = control.batch_index
            self.tracker = StaticTargetRefinement()
            self.confirmation = None
            self.applied = False
        previous_stage = control.stage
        motor = control.total_steps
        box = scene.get("target_box") or {}
        if previous_stage in ("TRANSPORT", "PREPLACE_OBSERVE"):
            confirmed = self.tracker.observe(motor, box)
            if confirmed is not None:
                self.confirmation = {
                    **confirmed,
                    "geometry_version": box.get("geometry_version"),
                    "anchor_yaw": box.get("yaw"),
                }
        action = self.original_act(observation, scene)
        completed_view = self.batch in getattr(control, "_v9_preplace_observed", set())
        transition = previous_stage == "TRANSPORT" and control.stage == "PLACE"
        if transition and completed_view and not self.applied:
            self.apply(motor)
        return action

    def apply(self, motor):
        control, confirmation = self.control, self.confirmation
        reference = control._target_box_reference
        if confirmation is None or reference is None or control._placement_goal is None:
            return
        if reference.get("geometry_version") != confirmation["geometry_version"]:
            return
        if reference.get("yaw") != confirmation["anchor_yaw"]:
            return
        if not np.allclose(
            reference["center"], confirmation["anchor_center"], atol=1e-9, rtol=0
        ):
            return
        offset = np.asarray(confirmation["offset_world_m"])
        position, rotation = control._placement_goal
        control._placement_goal = (np.asarray(position).copy() + offset, rotation)
        refined = copy.deepcopy(reference)
        refined["center"] = (np.asarray(reference["center"]) + offset).tolist()
        refined["public_static_refinement"] = copy.deepcopy(confirmation)
        control._target_box_reference = refined
        event = {
            "event": "apply_public_static_target_refinement",
            "batch_index": self.batch,
            "decision_motor": motor,
            "first_effective_motor": control.total_steps,
            **confirmation,
        }
        if control.current_report is not None:
            control.current_report["target_box_reference"] = copy.deepcopy(refined)
            control.current_report["placement_goal_position"] = control._placement_goal[
                0
            ].tolist()
            control.current_report["public_static_refinement"] = copy.deepcopy(event)
        self.applied = True
        self.emit(event)

    def restore(self):
        if not self.installed:
            return
        if self.control.act is not self.wrapper:
            raise ValueError("Another component replaced the target-refinement hook")
        self.control.act = self.original_act
        self.installed = False
