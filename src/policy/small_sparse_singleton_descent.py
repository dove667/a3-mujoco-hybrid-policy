"""Correct unreachable descents for intermediate singletons in sparse ten-item routes."""

from dual_target_continuation import install_base_geometry_hook
from integrated_wall_clearance import IntegratedWallClearance
from multitarget_policy import configured


class SmallSparseSingletonDescent(IntegratedWallClearance):
    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        bridge = getattr(self, "source_view_bridge", None)
        if geometry is None or bridge is None or bridge.control is not geometry.control:
            return
        control = geometry.control
        adapter = control.explicit_packet_adapter
        operations = adapter.operations
        if (len(control.slots) != 10 or adapter.initial_count
                or sum(op["count"] for op in operations) != 10):
            return
        batches = {index for index in range(1, len(operations) - 1) if operations[index]["count"] == 1}
        if batches:
            self.install_source_descent(geometry, bridge, batches, neural_alignment_only=True)


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallSparseSingletonDescent)
