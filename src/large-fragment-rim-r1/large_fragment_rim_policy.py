"""Extend the frozen baseline's rim tracker to supported empty large fragments."""

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

from consistent_rim_camera import ConsistentRimRefresh
from consistent_rim_policy import ConsistentRimDiagnostic, make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_rim_template import PublicRimTemplate
from public_target_pose_policy import NominalVision


class LargeFragmentRimDiagnostic(ConsistentRimDiagnostic):
    def start(self, observation):
        super().start(observation)
        if not self.variable_branch or self.rim_refresh is not None:
            return
        initial = next(row["refined"] for row in self.events
                       if row.get("event") == "initial_public_target_scene")
        instances = initial.get("instances", [])
        if len(instances) != 1 or instances[0].get("desired_count_prediction") != 20:
            return
        try:
            tracker = PublicRimTemplate(initial)
        except ValueError:
            return
        nominal = NominalVision(load_config(resource_root() / "configs/cookie_batch.yaml"))

        def current_front_camera(current):
            return nominal._robot_cameras(current)["front"]

        self.rim_refresh = ConsistentRimRefresh(
            self.inner.vision, self.inner.controller, tracker, current_front_camera, self.emit_neural,
        )
        self.emit_neural({"event": "declare_large_fragment_rim", "enabled": True})


def make_candidate():
    install_base_geometry_hook()
    return configured(LargeFragmentRimDiagnostic)
