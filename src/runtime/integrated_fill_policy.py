"""Combine validated nonempty improvements with the empty-small rim extension."""
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from consistent_rim_camera import ConsistentRimRefresh
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_spacing_policy import NonemptySpacingDiagnostic
from nonempty_spacing_policy import make_candidate as make_control
from public_target_pose_policy import NominalVision
from small_complete_rim import SmallEmptyRimTemplate

__all__ = ["make_candidate", "make_control"]


class IntegratedFillDiagnostic(NonemptySpacingDiagnostic):
    def start(self, observation):
        super().start(observation)
        route = next(event for event in self.events
                     if event.get("event") == "declare_sparse_complete_source_route")
        enabled = False
        reason = "existing_helper_or_outside_small_complete_route"
        if route["enabled"] and self.rim_refresh is None:
            initial = next(event["refined"] for event in self.events
                           if event.get("event") == "initial_public_target_scene")
            try:
                tracker = SmallEmptyRimTemplate(initial)
            except ValueError:
                reason = "unsupported_initial_small_rim"
            else:
                nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))

                def camera_for_observation(current):
                    return nominal._robot_cameras(current)["front"]

                self.rim_refresh = ConsistentRimRefresh(
                    self.inner.vision, self.inner.controller, tracker,
                    camera_for_observation, self.emit_neural)
                enabled = True
                reason = "supported_initial_empty_small_rim"
        self.emit_neural({
            "event": "declare_integrated_small_rim", "enabled": enabled, "reason": reason,
            "scope": "Existing empty-small complete-source route;nonempty and large helpers retained",
            "unchanged": "All16 models,source/grasp/contact and constituent thresholds",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedFillDiagnostic)
