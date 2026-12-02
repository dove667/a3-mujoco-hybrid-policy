"""Test first-descent retreat on the registered public source policy."""

from dual_target_continuation import install_base_geometry_hook
from first_source_retreat_policy import FirstSourceRetreat
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic
from registered_posture_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class RegisteredFirstSourceRetreatDiagnostic(RegisteredPostureDiagnostic):
    first_source_retreat = None

    def start(self, observation):
        super().start(observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.first_source_retreat = FirstSourceRetreat(geometry.control, self.emit_neural)

    def restore_first_source_retreat(self):
        if self.first_source_retreat is not None:
            self.first_source_retreat.restore()
            self.first_source_retreat = None

    def reset(self, context):
        self.restore_first_source_retreat()
        super().reset(context)

    def close(self):
        self.restore_first_source_retreat()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(RegisteredFirstSourceRetreatDiagnostic)
