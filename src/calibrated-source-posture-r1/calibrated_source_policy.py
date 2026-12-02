"""Test calibrated RGB posture operating points before unchanged tactile verification."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic


class CalibratedPostureDiagnostic(TargetInstanceFallbackDiagnostic):
    posture_threshold = .98

    def start(self, observation):
        super().start(observation)
        helper = getattr(self, "variable_geometry_helper", None)
        previous = None
        if helper is not None:
            previous = helper.upright_threshold
            helper.upright_threshold = self.posture_threshold
            for event in self.events:
                if event.get("event") == "initial_public_variable_conditional_posture":
                    event["inherited_conditional_upright_threshold"] = previous
                    event["conditional_upright_threshold"] = self.posture_threshold
        self.emit_neural({
            "event": "configure_public_source_posture_operating_point",
            "enabled": helper is not None, "previous_threshold": previous,
            "actual_threshold": self.posture_threshold,
            "unchanged": "Presence threshold,geometry,force/width/contact guards,weights and budgets",
            "input_contract": "Existing public RGB posture scores;no taskID/seed/quota/GT",
        })


class ConservativePostureDiagnostic(CalibratedPostureDiagnostic):
    posture_threshold = .95


class ContactValidatedPostureDiagnostic(CalibratedPostureDiagnostic):
    posture_threshold = .70


def make_control():
    install_base_geometry_hook()
    return configured(CalibratedPostureDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(ConservativePostureDiagnostic)


def make_probe():
    install_base_geometry_hook()
    return configured(ContactValidatedPostureDiagnostic)
