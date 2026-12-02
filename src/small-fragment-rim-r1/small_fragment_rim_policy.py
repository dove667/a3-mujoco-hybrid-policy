"""Track a supported empty small box on the variable-packet branch."""
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from consistent_rim_camera import ConsistentRimRefresh
from consistent_rim_policy import ConsistentRimDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_target_pose_policy import NominalVision
from small_complete_rim import SmallEmptyRimTemplate


class SmallFragmentRimDiagnostic(ConsistentRimDiagnostic):
    def start(self, observation):
        super().start(observation)
        if not self.variable_branch or self.rim_refresh is not None:
            return
        initial = next(event["refined"] for event in self.events
                       if event.get("event") == "initial_public_target_scene")
        try:
            tracker = SmallEmptyRimTemplate(initial)
        except ValueError:
            return
        nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))

        def front_camera(current):
            return nominal._robot_cameras(current)["front"]

        self.rim_refresh = ConsistentRimRefresh(
            self.inner.vision, self.inner.controller, tracker, front_camera, self.emit_neural,
        )
        self.emit_neural({"event": "declare_small_fragment_rim", "enabled": True})


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallFragmentRimDiagnostic)
