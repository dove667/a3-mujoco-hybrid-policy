"""Leave room for the final packet when first filling the second dual-box target."""

from collections.abc import Mapping

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from dual_lateral_rim import DualLateralRim
from dual_target_continuation import COLUMNS, install_base_geometry_hook
from multitarget_policy import configured
from nominal_target_rim import fit_rim
from public_controller_readout import policy_controller
from public_target_pose_policy import NominalVision


class DualSpareLaneClearance(DualLateralRim):
    spare_lane_target = None

    def reset(self, context):
        self.spare_lane_target = None
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        review = next((row for row in reversed(self.events)
                       if row.get("event") == "review_first_dual_box_lateral_rim"), None)
        if review is None or not review["accepted"]:
            return
        schedule = self.multitarget_schedule
        index = schedule["batch_target_indices"][1]
        spare = schedule["targets"][index]
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        box = config.cookie_transfer
        camera = NominalVision(config)._robot_cameras(observation)["front"]
        geometry = (
            np.asarray(box.target_bin_half_size_m) + box.bin_wall_thickness_m,
            box.target_bin_world_position_m[2] + box.target_bin_wall_height_m,
        )
        center = np.asarray(spare["center_xy_m"])
        yaw = spare["yaw"]
        fit = fit_rim([observation["observation.images.front"]], camera, center, yaw, geometry)
        width_axis = np.array([np.cos(yaw), np.sin(yaw)])
        lateral_error = float(abs((np.asarray(fit["center_xy_m"]) - center) @ width_axis))
        accepted = (
            lateral_error <= .002
            and min(fit["edge_scores"][:2]) >= .08
            and min(fit["edge_scores"][2:]) >= .12
            and fit["score_margin"] >= .002
        )
        if accepted:
            self.spare_lane_target = index
        self.emit_neural({
            "event": "review_dual_spare_rim_for_lane_clearance",
            "target_instance": index,
            "accepted": accepted,
            "lateral_difference_m": lateral_error,
            **fit,
        })

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.spare_lane_target is None or not self.continuation_installed:
            return
        control = policy_controller(self)
        if (control is None or tuple(getattr(control, "public_target_columns", ())) != COLUMNS
                or getattr(control, "_spare_lane_clearance_installed", False)):
            return
        original = control._place_pose
        logged = False

        def place_pose(scene, clearance=0.0):
            nonlocal logged
            position, rotation = original(scene, clearance)
            if (self.routed_target != self.spare_lane_target or control.batch_index != 1
                    or control.count != 5 or control._repairing):
                return position, rotation
            box = control._target_box_reference
            center = np.asarray(control._expected_local_center)
            if box is None or center.shape != (3,) or not np.isfinite(center).all() or center[0] <= 0:
                return position, rotation

            geometry = control.geometry
            if isinstance(geometry, Mapping):
                size = geometry["target_bin_half_size_m"]
                wall = geometry["bin_wall_thickness_m"]
            else:
                size = geometry.target_bin_half_size_m
                wall = geometry.bin_wall_thickness_m
            margin = float(size[0] - wall - control.half_size[0] - center[0])
            yaw = float(box["yaw"])
            if not np.isfinite([margin, yaw]).all():
                return position, rotation
            shift = min(.003, margin - .002)
            if shift < .0001:
                return position, rotation

            control._expected_local_center = center + [shift, 0., 0.]
            if not logged:
                logged = True
                self.emit_neural({
                    "event": "reserve_dual_spare_final_lane_clearance",
                    "batch": 1,
                    "target_instance": self.spare_lane_target,
                    "outward_shift_m": shift,
                    "nominal_wall_margin_after_m": margin - shift,
                })
            return position + shift * np.array([np.cos(yaw), np.sin(yaw), 0.]), rotation

        control._place_pose = place_pose
        control._spare_lane_clearance_installed = True


def make_candidate():
    install_base_geometry_hook()
    return configured(DualSpareLaneClearance)
