"""Install staged late transport on the frozen integrated public policy."""

from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r2 import FrozenIntegratedSmallRimDiagnostic
from multitarget_policy import configured
from vertical_first_transport import VerticalFirstTransport


class VerticalFirstTransportDiagnostic(FrozenIntegratedSmallRimDiagnostic):
    vertical_first_transport = None

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        initial = next(row["refined"] for row in self.events
                       if row.get("event") == "initial_public_target_scene")
        instances = initial.get("instances", [])
        if len(instances) != 1 or instances[0].get("desired_count_prediction") != 20:
            return
        control = self.inner.controller
        if len(control.slots) == 20 and control.explicit_packet_adapter.initial_count == 0:
            self.vertical_first_transport = VerticalFirstTransport(control, self.emit_neural)

    def restore_transport(self):
        if self.vertical_first_transport is not None:
            self.vertical_first_transport.restore()
            self.vertical_first_transport = None

    def reset(self, context):
        self.restore_transport()
        super().reset(context)

    def close(self):
        self.restore_transport()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(VerticalFirstTransportDiagnostic)
