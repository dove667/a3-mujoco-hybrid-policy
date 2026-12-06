"""Use the frozen packet controller with a first-packet posture conflict gate."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control

from first_packet_upright_conflict import FirstPacketUprightConflict


class FirstPacketUprightDiagnostic(Stable90Diagnostic):
    first_packet_upright = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is not None:
            self.first_packet_upright = FirstPacketUprightConflict(
                geometry.control, geometry, self.emit_neural,
            )

    def restore_first_packet_upright(self):
        if self.first_packet_upright is not None:
            self.first_packet_upright.restore()
            self.first_packet_upright = None

    def reset(self, context):
        self.restore_first_packet_upright()
        super().reset(context)

    def close(self):
        self.restore_first_packet_upright()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(FirstPacketUprightDiagnostic)
