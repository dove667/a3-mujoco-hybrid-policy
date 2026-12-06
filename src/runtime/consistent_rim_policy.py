"""Keep current and initial public rim projections in the same coordinate frame."""

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from consistent_rim_camera import ConsistentRimRefresh
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_rim_policy import PublicRimDiagnostic
from public_rim_policy import make_candidate as make_control
from public_target_pose_policy import NominalVision

__all__ = ["make_candidate", "make_control"]


class ConsistentRimDiagnostic(PublicRimDiagnostic):
    def start(self, observation):
        super().start(observation)
        previous = self.rim_refresh
        if previous is not None:
            # Match the public robot-camera construction used by the initial scene.
            nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))
            def camera_for_observation(current):
                return nominal._robot_cameras(current)["front"]
            previous.restore()
            self.rim_refresh = ConsistentRimRefresh(
                previous.vision, previous.control, previous.tracker,
                camera_for_observation, self.emit_neural)
        self.emit_neural({
            "event": "declare_consistent_public_rim_camera",
            "enabled": self.rim_refresh is not None,
            "projection_frame": "Unadjusted public robot camera,same as initial target",
            "unchanged": "Legacy source camera corrections,all weights,thresholds and PLACE freeze",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(ConsistentRimDiagnostic)
