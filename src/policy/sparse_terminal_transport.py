"""Lift a verified terminal four-cookie load clear before moving sideways."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from sparse_terminal_tracking import SparseTerminalTrackingPolicy
from variable_neural_geometry import packet_indices
from vertical_first_transport import VerticalFirstTransport


class TerminalPacketTransport(VerticalFirstTransport):
    MINIMUM_RISE_M = .040

    def __init__(self, control, packet, emit):
        self.source_packet = packet
        self.crossed = set()
        super().__init__(control, emit)

    def payload_verified(self, report):
        control = self.control
        return (
            control.batch_index == 0 and control.count == 4
            and packet_indices(control) == self.source_packet
            and report.get("grasp_verified") is True
            and report.get("quantity_verified") is True
            and report.get("count_verified") is True
            and report.get("observed_held_count") == 4
        )

    def eligible(self, report, pads):
        key = self.control.batch_index, report.get("attempt")
        return (
            key not in self.crossed
            and not self.control._repairing
            and self.payload_verified(report)
            and min(pads) >= .25 and max(pads) <= 2.5
        )

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        action, reached = super().servo(observation, target, rotation, speed, tolerance)
        if reached and self.active is not None and self.active["phase"] == "translate":
            key = self.active["key"]
            self.crossed.add(key)
            self.active = None
            self.emit({
                "event": "complete_vertical_first_terminal_packet_transport",
                "batch": key[0],
                "attempt": key[1],
                "motor": int(self.control.total_steps),
            })
        return action, reached


class SparseTerminalTransportPolicy(SparseTerminalTrackingPolicy):
    terminal_transport = None

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        if control is not None and self.opening_packet is not None:
            self.terminal_transport = TerminalPacketTransport(control, self.opening_packet, self.emit_neural)

    def remove_terminal_transport(self):
        if self.terminal_transport is not None:
            self.terminal_transport.restore()
            self.terminal_transport = None

    def reset(self, context):
        self.remove_terminal_transport()
        super().reset(context)

    def close(self):
        self.remove_terminal_transport()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTerminalTransportPolicy)
