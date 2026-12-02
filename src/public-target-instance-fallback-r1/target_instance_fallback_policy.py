"""Preserve multi-box routing from confident neural instances if contour fitting fails."""

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from dual_target_continuation import install_base_geometry_hook
from joint_payload_spacing_policy import JointPayloadSpacingDiagnostic
from multitarget_policy import configured
from public_target_instance_fallback import select_instance_fallback


class TargetInstanceFallbackDiagnostic(JointPayloadSpacingDiagnostic):
    def start(self, observation):
        super().start(observation)
        if self.multitarget_schedule is not None:
            return
        event = next(event for event in self.events
                     if event.get("event") == "initial_public_target_scene")
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        schedule = select_instance_fallback(
            event["coarse"], self.events[0]["capacity"],
            minimum_separation_m=2 * min(config.cookie_transfer.target_bin_half_size_m))
        if schedule is not None:
            self.multitarget_schedule = schedule
        self.emit_neural({
            "event": "fallback_public_target_instances", "enabled": schedule is not None,
            "schedule": schedule,
            "input_contract": "Initial public RGB model predictions,nominal CAD;no quota/taskID/GT",
            "scope": "Only when the original contour-supported routing was unavailable",
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(TargetInstanceFallbackDiagnostic)
