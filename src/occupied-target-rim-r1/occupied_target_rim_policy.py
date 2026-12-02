"""Test nominal-camera rim tracking after local occupancy has selected a nonempty plan."""
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from consistent_rim_camera import ConsistentRimRefresh
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupied_target_rim import OccupiedTargetRimTemplate
from public_target_pose_policy import NominalVision
from target_slot_policy import TargetSlotDiagnostic
from target_slot_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class OccupiedTargetRimDiagnostic(TargetSlotDiagnostic):
    def start(self, observation):
        super().start(observation)
        declaration = next(e for e in self.events
                           if e.get("event") == "declare_public_nonempty_target_plan")
        enabled = False
        reason = "outside_confident_nonempty_route"
        if declaration["enabled"] and self.rim_refresh is None:
            scene = next(e["refined"] for e in self.events
                         if e.get("event") == "initial_public_target_scene")
            try:
                tracker = OccupiedTargetRimTemplate(scene)
            except ValueError:
                reason = "unsupported_initial_occupied_rim"
            else:
                nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))

                def camera_for_observation(current):
                    return nominal._robot_cameras(current)["front"]

                self.rim_refresh = ConsistentRimRefresh(
                    self.inner.vision, self.inner.controller, tracker,
                    camera_for_observation, self.emit_neural)
                enabled, reason = True, "supported_nonempty_nominal_camera_rim"
        self.emit_neural({
            "event": "declare_occupied_target_nominal_rim", "enabled": enabled,
            "reason": reason, "input_contract": "Public RGB,nominal robot camera,inferred target pose/occupancy",
            "unchanged": "All models,grasp/contact/source rules,rigid-rim gates/cache/PLACE freeze",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(OccupiedTargetRimDiagnostic)
