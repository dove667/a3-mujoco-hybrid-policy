"""Use initial RGB source geometry and a public grasp frame for placement planning."""

import numpy as np
from grasp_anchor_geometry import anchored_payload, source_group_center
from v10_leaves_17e0363838a9.two5_inner.rule_controller import gap_from_opening


class SourceAnchorPlanning:
    def __init__(self, control, vision, reference, endpoints, emit):
        self.control = control
        self.vision = vision
        self.reference = reference
        self.endpoints = np.asarray(endpoints).copy()
        self.emit = emit
        self.original = control._place_pose
        self.key = None
        self.geometry = None
        control._place_pose = self.place_pose

    def restore(self):
        self.control._place_pose = self.original

    def capture(self):
        control = self.control
        report = control.current_report or {}
        observation = control._obs
        pads = np.asarray(observation['observation.force'])[12:14]
        measured = report.get('measured_gripper_opening')
        rotation = np.asarray(control._selected_rotation)
        if (report.get('grasp_verified') is not True or measured is None
                or min(pads) < max(.25, control._stable_force) or max(pads) > 2.2
                or abs(pads[0] - pads[1]) > .25
                or abs(gap_from_opening(float(observation['observation.state'][7]))
                       - gap_from_opening(float(measured))) > .0008
                or abs(rotation[2, 2]) < np.cos(np.deg2rad(10))):
            return False
        indices = list(control.ledger['planned_indices'])
        center = source_group_center(self.endpoints, self.vision.layout, indices,
                                     control.geometry.cookie_model_z_m)
        local_center, local_rotation = anchored_payload(center, rotation, self.reference.eef)
        if np.linalg.norm(local_center) > .10:
            return False
        self.geometry = local_center, local_rotation
        self.emit({'event': 'source_rgb_grasp_anchor_for_planning',
                   'controller_step': control.total_steps, 'batch': control.batch_index,
                   'reference_generation': self.reference.generation,
                   'indices': indices, 'source_center_rgb': center.tolist(),
                   'grasp_reference_public': self.reference.eef.tolist(),
                   'planning_center_tool': local_center.tolist(),
                   'planning_rotation_tool': local_rotation.tolist()})
        return True

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        if control.stage not in {'TRANSPORT', 'PLACE', 'INNER_TARGET_VIEW'} or self.reference.eef is None:
            return self.original(scene, clearance)
        key = control.batch_index, self.reference.generation
        if key != self.key:
            self.key, self.geometry = key, None
        if self.geometry is None and not self.capture():
            return self.original(scene, clearance)
        raw_center, raw_rotation = control._held_center_local, control._held_cookie_local
        control._held_center_local, control._held_cookie_local = self.geometry
        try:
            if control.current_report is not None:
                control.current_report.update(
                    planning_held_geometry_source='initial RGB source grid + public grasp reference',
                    planning_held_center_tool=self.geometry[0].tolist(),
                    planning_held_rotation_tool=self.geometry[1].tolist())
            return self.original(scene, clearance)
        finally:
            # Raw vision, count and slip evidence remain available to the controller.
            control._held_center_local, control._held_cookie_local = raw_center, raw_rotation
