"""Compare carrying translation caps within the same public neural-source system."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from neural_confidence_gate_policy import Joint90_85Diagnostic
from public_controller_readout import policy_controller
from transport_step_cap import TransportStepCap


class TransportStepDiagnostic(Joint90_85Diagnostic):
    enable_transport_step_cap = False

    def reset(self, context):
        super().reset(context)
        self.transport_step_helper = None

    def ensure_anchor(self):
        super().ensure_anchor()
        if getattr(self, "transport_step_helper", None) is not None:
            return
        control = policy_controller(self)
        if control is None:
            return
        self.transport_step_helper = TransportStepCap(
            control, self.emit_neural, enabled=self.enable_transport_step_cap
        )
        self.emit_neural(
            {
                "event": "declare_public_transport_step_cap",
                "enabled": self.enable_transport_step_cap,
                "maximum_translation_step_m": 0.0075,
                "scope": "TRANSPORT only; original rotations, contact/grasp checks and placement retained",
            }
        )

    def close(self):
        helper = getattr(self, "transport_step_helper", None)
        if helper is not None:
            self.emit_neural(
                {
                    "event": "final_public_transport_step_cap",
                    "enabled": self.enable_transport_step_cap,
                    "changed_servo_calls": helper.changed_calls,
                    "changed_batches": sorted(helper.reported_batches),
                }
            )
            helper.restore()
            self.transport_step_helper = None
        super().close()


class EnabledTransportStepDiagnostic(TransportStepDiagnostic):
    enable_transport_step_cap = True


def make_control():
    install_base_geometry_hook()
    return configured(TransportStepDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledTransportStepDiagnostic)
