"""Test smaller release clearance inside the unchanged readiness visual system."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from public_dual_geometry_policy import make_candidate as make_reference
from release_clearance import ReleaseClearance
from source_readiness_policy import ReadinessDiagnostic

__all__ = ["make_candidate", "make_control", "make_reference"]


class ReleaseClearanceDiagnostic(ReadinessDiagnostic):
    release_clearance_enabled = False

    def reset(self, context):
        helper = getattr(self, "release_clearance_helper", None)
        if helper is not None:
            helper.restore()
        self.release_clearance_helper = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.started
            or getattr(self, "release_clearance_helper", None) is not None
        ):
            return
        control = policy_controller(self)
        if control is None:
            return
        self.release_clearance_helper = ReleaseClearance(
            control, 0.003, self.emit_neural, enabled=self.release_clearance_enabled
        )
        self.emit_neural(
            {
                "event": "declare_public_release_clearance",
                "enabled": self.release_clearance_enabled,
                "extra_gap_m": 0.003,
                "scope": "Verified PLACE-to-OPEN only; original arm/contact/count/trial/placement checks",
            }
        )

    def close(self):
        helper = getattr(self, "release_clearance_helper", None)
        if helper is not None:
            self.emit_neural(
                {
                    "event": "final_public_release_clearance",
                    "enabled": self.release_clearance_enabled,
                    "changed_releases": helper.changed_releases,
                }
            )
            helper.restore()
            self.release_clearance_helper = None
        super().close()


class EnabledReleaseClearance(ReleaseClearanceDiagnostic):
    release_clearance_enabled = True


def make_control():
    install_base_geometry_hook()
    return configured(ReleaseClearanceDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledReleaseClearance)
