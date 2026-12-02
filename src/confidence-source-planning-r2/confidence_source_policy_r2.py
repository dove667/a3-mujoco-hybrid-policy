"""Use the same visual models with confidence-aware initial large-source plans."""

import occupancy_planning_policy as planning
import public_dual_geometry_policy as parent
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured

from confidence_plan_switch import select_initial_plan

ORIGINAL = planning.select_disjoint_windows
ACTIVE = None


def select(probability, packets, threshold=0.95):
    policy = ACTIVE
    chosen, event = select_initial_plan(
        probability,
        packets,
        threshold,
        ORIGINAL,
        policy is not None and policy.enable_confidence_planning,
    )
    if event is not None:
        policy.events.append(
            {
                **event,
                "motor_index": len(policy.executed_actions),
                "timing_basis": "Zero-based next final motor command",
            }
        )
    return chosen


class ConfidenceSourceDiagnostic(parent.EnabledNominalDualDiagnostic):
    enable_confidence_planning = False

    def start(self, observation):
        global ACTIVE
        ACTIVE = self
        # Parent reset calls close(), which restores the original selector.
        planning.select_disjoint_windows = select
        super().start(observation)

    def close(self):
        global ACTIVE
        try:
            super().close()
        finally:
            if ACTIVE is self:
                ACTIVE = None
            planning.select_disjoint_windows = ORIGINAL


class EnabledConfidenceSourceDiagnostic(ConfidenceSourceDiagnostic):
    enable_confidence_planning = True


def make_control():
    install_base_geometry_hook()
    planning.select_disjoint_windows = select
    return configured(ConfidenceSourceDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    planning.select_disjoint_windows = select
    return configured(EnabledConfidenceSourceDiagnostic)
