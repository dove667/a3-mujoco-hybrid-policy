"""Extend nominal-camera target tracking to supported variable-packet fragments."""
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from consistent_rim_camera import ConsistentRimRefresh
from dual_target_continuation import install_base_geometry_hook
from integrated_fill_policy import IntegratedFillDiagnostic
from integrated_fill_policy import make_candidate as make_control
from multitarget_policy import configured
from public_rim_template import PublicRimTemplate
from public_target_pose_policy import NominalVision
from small_complete_rim import SmallEmptyRimTemplate

__all__ = ["make_candidate", "make_control"]


class FragmentRimDiagnostic(IntegratedFillDiagnostic):
    def start(self, observation):
        super().start(observation)
        enabled = False
        reason = "existing_helper_or_nonvariable_route"
        if self.variable_branch and self.rim_refresh is None:
            initial = next(e["refined"] for e in self.events
                           if e.get("event") == "initial_public_target_scene")
            instances = initial.get("instances", [])
            capacity = instances[0].get("desired_count_prediction") if len(instances) == 1 else None
            tracker_kind = {10: SmallEmptyRimTemplate, 20: PublicRimTemplate}.get(capacity)
            reason = "unsupported_initial_empty_fragment_rim"
            if tracker_kind is not None:
                try:
                    tracker = tracker_kind(initial)
                except ValueError:
                    pass
                else:
                    nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))

                    def camera_for_observation(current):
                        return nominal._robot_cameras(current)["front"]

                    self.rim_refresh = ConsistentRimRefresh(
                        self.inner.vision, self.inner.controller, tracker,
                        camera_for_observation, self.emit_neural)
                    enabled = True
                    reason = "supported_empty_fragment_nominal_camera_rim"
        self.emit_neural({
            "event": "declare_fragment_nominal_rim", "enabled": enabled, "reason": reason,
            "scope": "Single public empty cap10/cap20 variable-packet route lacking a current rim helper",
            "unchanged": "All16 models,source/grasp/contact,packet spacing,rigid-rim thresholds/cache/PLACE freeze",
            "input_contract": "Public RGB,nominal camera,inferred capacity/occupancy and own route state",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(FragmentRimDiagnostic)
