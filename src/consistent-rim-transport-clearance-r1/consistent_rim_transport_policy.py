"""Compare occupied-lane carry clearance on the frozen consistent-rim policy."""

from consistent_rim_policy import ConsistentRimDiagnostic
from consistent_rim_policy import make_candidate as make_control
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupied_lane_transport_policy import OccupiedLaneTransport

__all__ = ["make_control", "make_margin12", "make_margin20"]


class ConsistentRimTransport12(ConsistentRimDiagnostic):
    margin_m = 0.012

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        initial = next(row["refined"] for row in self.events
                       if row.get("event") == "initial_public_target_scene")
        instances = initial.get("instances", [])
        if len(instances) != 1 or instances[0].get("desired_count_prediction") != 20:
            return
        controller = self.inner.controller
        if len(controller.slots) != 20 or controller.explicit_packet_adapter.initial_count != 0:
            return
        self.carry_clearance = OccupiedLaneTransport(controller, self.margin_m, self.emit_neural)

    def restore_carry_clearance(self):
        helper = getattr(self, "carry_clearance", None)
        if helper is not None:
            helper.restore()
            self.carry_clearance = None

    def reset(self, context):
        self.restore_carry_clearance()
        super().reset(context)

    def close(self):
        self.restore_carry_clearance()
        super().close()


class ConsistentRimTransport20(ConsistentRimTransport12):
    margin_m = 0.020


def make_margin12():
    install_base_geometry_hook()
    return configured(ConsistentRimTransport12)


def make_margin20():
    install_base_geometry_hook()
    return configured(ConsistentRimTransport20)
