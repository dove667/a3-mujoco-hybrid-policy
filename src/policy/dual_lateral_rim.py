"""Correct the width-wise center of the first dual-box target from public RGB."""

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from corroborated_sparse_inventory import CorroboratedSparseInventory
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nominal_target_rim import fit_rim
from public_target_pose_policy import NominalVision


FALLBACK_GEOMETRY = "Confident public RGB empty small-target instances;nominal ten-slot CAD"


class DualLateralRim(CorroboratedSparseInventory):
    def start(self, observation):
        super().start(observation)
        schedule = self.multitarget_schedule
        if schedule is None or len(schedule["targets"]) != 2:
            return
        index = schedule["batch_target_indices"][0]
        proposal = schedule["targets"][index]
        if proposal.get("basis") == "Nominal rigid rim fitted to the public front RGB":
            return

        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        box = config.cookie_transfer
        camera = NominalVision(config)._robot_cameras(observation)["front"]
        geometry = (
            np.asarray(box.target_bin_half_size_m) + box.bin_wall_thickness_m,
            box.target_bin_world_position_m[2] + box.target_bin_wall_height_m,
        )
        center = np.asarray(proposal["center_xy_m"])
        yaw = proposal["yaw"]
        if proposal.get("basis") == FALLBACK_GEOMETRY:
            verified = self.review_fallback_rim(observation, camera, center, yaw, geometry)
            if verified is not None:
                schedule["targets"][index] = {
                    **proposal, "center_xy_m": verified["center_xy_m"],
                    "basis": "Public RGB front rim with all four edges verified",
                }
                self.emit_neural({
                    "event": "refine_dual_fallback_from_full_front_rim", "target_instance": index,
                    "prior_center_xy_m": center.tolist(), **verified,
                })
                return
        fit = fit_rim([observation["observation.images.front"]], camera, center, yaw, geometry)
        width_axis = np.array([np.cos(yaw), np.sin(yaw)])
        shift = float((np.asarray(fit["center_xy_m"]) - center) @ width_axis)
        long_edges, end_edges = fit["edge_scores"][:2], fit["edge_scores"][2:]
        accepted = (
            .005 <= abs(shift) <= .009
            and min(long_edges) >= .18
            and min(end_edges) >= .10
            and max(end_edges) >= .18
            and fit["score_margin"] > 0
        )
        if accepted:
            schedule["targets"][index] = {
                **proposal,
                "center_xy_m": (center + shift * width_axis).tolist(),
                "basis": "Public rigid rim width-axis refinement of the initial dual-box pose",
            }
        self.emit_neural({
            "event": "review_first_dual_box_lateral_rim",
            "target_instance": index,
            "accepted": accepted,
            "lateral_shift_m": shift,
            "prior_center_xy_m": center.tolist(),
            **fit,
        })

    @staticmethod
    def review_fallback_rim(observation, camera, center, yaw, geometry):
        fit = fit_rim([observation["observation.images.front"]], camera, center, yaw, geometry,
                      require_four_edges=True)
        if fit is None or min(fit["edge_scores"]) < .18 or fit["score_margin"] < .003:
            return None
        delta = np.asarray(fit["center_xy_m"]) - center
        along_row = float(delta @ [-np.sin(yaw), np.cos(yaw)])
        across_row = float(delta @ [np.cos(yaw), np.sin(yaw)])
        if not .010 <= abs(along_row) <= .022 or abs(across_row) > .008:
            return None
        return {**fit, "along_row_m": along_row, "across_row_m": across_row}


def make_candidate():
    install_base_geometry_hook()
    return configured(DualLateralRim)
