"""Apply borderline inventory recovery at the active whole-packet planner."""

import whole_packet_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from stable90_policy import Stable90Diagnostic, make_candidate as make_control

from borderline_inventory_policy import choose_with_rescue


class BorderlineInventoryDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        original = whole_packet_policy.choose_whole_operations

        def choose(control, probability, scene, emit=None):
            def original_plan(owner, presence, target):
                return original(owner, presence, target, emit)

            return choose_with_rescue(original_plan, control, probability, scene, self.emit_neural)

        whole_packet_policy.choose_whole_operations = choose
        try:
            super().start(observation)
        finally:
            whole_packet_policy.choose_whole_operations = original


def make_candidate():
    install_base_geometry_hook()
    return configured(BorderlineInventoryDiagnostic)
