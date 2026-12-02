"""Couple initial large-source selection to the existing geometry handoff gate."""

import confidence_source_policy_r2 as source
import large_upright_policy as upright
from dual_target_continuation import install_base_geometry_hook
from local_source_policy_r2 import LocalSlow, make_parent_slow
from local_source_policy_r2 import make_local_slow as make_unrestricted_slow
from multitarget_policy import configured
from source_readiness_plan import select_ready_packets

__all__ = ["make_parent_slow", "make_readiness_slow", "make_unrestricted_slow"]


class ReadinessDiagnostic(LocalSlow):
    def start(self, observation):
        original = source.select_initial_plan

        def select(probability, packets, threshold, previous, enabled):
            chosen, event = original(probability, packets, threshold, previous, enabled)
            active = upright.ACTIVE_LARGE
            if event is None or active is None:
                return chosen, event
            selected, readiness = select_ready_packets(
                probability, active[0].probability, packets
            )
            self.events.append(
                {
                    **readiness,
                    "motor_index": len(self.executed_actions),
                    "timing_basis": "Zero-based next final motor command",
                }
            )
            event = {
                **event,
                "selected_groups": selected,
                "changed": selected != event["original_groups"],
                "used_threshold": readiness["used_presence_threshold"],
                "selection": "Complete source windows jointly supported by public presence and posture; unrestricted fallback",
                "posture_readiness_threshold": 0.85,
            }
            return selected, event

        source.select_initial_plan = select
        try:
            super().start(observation)
        finally:
            if source.select_initial_plan is not select:
                raise ValueError("Source planner changed outside its scoped start")
            source.select_initial_plan = original


def make_readiness_slow():
    install_base_geometry_hook()
    return configured(ReadinessDiagnostic)
