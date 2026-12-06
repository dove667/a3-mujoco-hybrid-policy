"""Apply the existing single-slot inventory recovery before sparse planning."""

import whole_packet_policy
from borderline_inventory_policy import choose_with_rescue
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from sparse_alignment_trial import SparseAlignmentTrial


class BorderlineSparseTrial(SparseAlignmentTrial):
    def start(self, observation):
        choose = whole_packet_policy.choose_whole_operations

        def choose_with_borderline_slot(control, probability, scene, emit=None):
            if len(control.slots) != 10:
                return choose(control, probability, scene, emit)

            def plan(current, scores, target):
                return choose(current, scores, target, emit)

            return choose_with_rescue(plan, control, probability, scene, self.emit_neural)

        # The whole-packet controller installs its own variable planner during start.
        whole_packet_policy.choose_whole_operations = choose_with_borderline_slot
        try:
            super().start(observation)
        finally:
            whole_packet_policy.choose_whole_operations = choose


def make_candidate():
    install_base_geometry_hook()
    return configured(BorderlineSparseTrial)
