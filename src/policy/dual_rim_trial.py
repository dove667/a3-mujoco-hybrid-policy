"""Correct a confident dual-target route using the projected nominal rim."""

import numpy as np

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nominal_target_rim import fit_rim
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_target_pose_policy import NominalVision


class DualRimTrial(PlacementLedgerContinuityDiagnostic):
    """Replace the first target center when the complete rim supports the change."""

    def start(self, observation):
        super().start(observation)
        schedule = self.multitarget_schedule
        if schedule is None or len(schedule["targets"]) != 2:
            return
        event = next(row for row in self.events if row.get("event") == "initial_public_target_scene")
        scene = event["refined"]
        if scene["count_probability"] < .95 or len(scene["instances"]) != 2:
            return

        # Both box geometries are known to the existing dual-target route. Fit
        # the forward target first because that is the observed collision site.
        index = max(range(2), key=lambda i: schedule["targets"][i]["center_xy_m"][1])
        proposal = schedule["targets"][index]
        center = np.asarray(proposal["center_xy_m"], dtype=float)
        visual = min(scene["instances"], key=lambda row: np.linalg.norm(np.asarray(row["center_xy_m"]) - center))
        visual_center = np.asarray(visual["center_xy_m"], dtype=float)
        if np.linalg.norm(visual_center - center) > .012:
            return
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        camera = NominalVision(config)._robot_cameras(observation)["front"]
        box = config.cookie_transfer
        geometry = (np.asarray(box.target_bin_half_size_m) + box.bin_wall_thickness_m,
                    box.target_bin_world_position_m[2] + box.target_bin_wall_height_m)
        fit = fit_rim(
            [observation["observation.images.front"]], camera,
            visual_center, visual["yaw_rad_mod_pi"], geometry,
        )
        delta = float(np.linalg.norm(np.asarray(fit["center_xy_m"]) - center))
        accepted = (
            .006 <= delta <= .012
            and min(fit["edge_scores"]) >= .12
            and fit["score_margin"] >= .002
        )
        if accepted:
            schedule["targets"][index] = {
                **proposal, "center_xy_m": fit["center_xy_m"],
                "basis": "Nominal rigid rim fitted to the public front RGB",
            }
        self.emit_neural({
            "event": "audit_public_dual_target_rim",
            "target_instance": index,
            "accepted": accepted,
            "prior_center_xy_m": center.tolist(),
            "center_shift_m": delta,
            **fit,
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(DualRimTrial)
