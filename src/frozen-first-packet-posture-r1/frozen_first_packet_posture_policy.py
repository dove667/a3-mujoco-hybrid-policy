"""Apply the tested first-packet posture conflict gate to the frozen release."""

from consistent_rim_policy import ConsistentRimDiagnostic
from consistent_rim_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from first_packet_upright_conflict import FirstPacketUprightConflict
from multitarget_policy import configured

__all__ = ["make_control", "make_candidate"]


class FrozenFirstPacketPostureDiagnostic(ConsistentRimDiagnostic):
    first_packet_upright = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None:
            return
        adapter = geometry.control.explicit_packet_adapter
        if not adapter.operations or adapter.initial_count != 0 or adapter.operations[0]["count"] != 5:
            return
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
    return configured(FrozenFirstPacketPostureDiagnostic)
