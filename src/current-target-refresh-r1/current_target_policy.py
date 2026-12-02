"""Evaluate bounded current-RGB target refresh on the frozen combined controller."""

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from combined_public_fill_policy import CombinedPublicFillDiagnostic
from combined_public_fill_policy import make_candidate as make_control
from current_target_refresh import CurrentTargetRefresh, eligible_refresh_scene
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_target_pose_policy import NominalVision
from target_scene_refinement import refine_target_regions

__all__ = ["make_candidate", "make_control"]


class CurrentTargetDiagnostic(CombinedPublicFillDiagnostic):
    def restore_current_target(self):
        helper = getattr(self, "current_target_refresh", None)
        if helper is not None:
            helper.restore()
            self.current_target_refresh = None

    def reset(self, context):
        self.restore_current_target()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.current_target_refresh = None
        scene = next(e["refined"] for e in self.events
                     if e.get("event") == "initial_public_target_scene")
        enabled = self.variable_branch and eligible_refresh_scene(scene, self.events[0]["capacity"])
        if enabled:
            config = load_config(resource_root() / "configs/cookie_batch.yaml")
            nominal = NominalVision(config)
            plane = (config.cookie_transfer.target_bin_world_position_m[2]
                     + config.cookie_transfer.target_bin_wall_height_m / 2)

            def read_scene(current):
                coarse = self.target_scene_reader.read(current)
                return refine_target_regions(
                    current["observation.images.front"],
                    nominal._robot_cameras(current)["front"], coarse, plane)

            self.current_target_refresh = CurrentTargetRefresh(
                self.inner.vision, self.inner.controller, read_scene, self.emit_neural)
        self.emit_neural({
            "event": "declare_current_public_target_refresh", "enabled": enabled,
            "scope": "Single confidently empty small target,existing variable transfer branch",
            "timing": "Current RGB during TRANSPORT/PREPLACE_OBSERVE;cache30own steps,reset each batch",
            "unchanged": "All weights,source logic,grip/slip/force guards,frozen PLACE goal",
            "input_contract": "Public RGB/state,nominal calibration and own controller progress",
        })

    def close(self):
        self.restore_current_target()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(CurrentTargetDiagnostic)
