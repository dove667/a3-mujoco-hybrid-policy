"""Ablate release-command retention on the public-input small-box system."""

from anchor_planning_policy import SameColumnAnchorDiagnostic, build_policy
from public_controller_readout import policy_controller
from release_opening_guard import ReleaseOpeningGuard


class OpenExitDiagnostic(SameColumnAnchorDiagnostic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.release_opening_guard = ReleaseOpeningGuard(self.events.append)

    def act(self, observation, task=''):
        before = policy_controller(self)
        previous_stage = before.stage if before is not None else None
        action = super().act(observation, task)
        control = policy_controller(self)
        if self.events[0]['capacity'] == 10 and control is not None:
            return self.release_opening_guard.apply(control, previous_stage, action)
        return action


def make_candidate():
    return build_policy(OpenExitDiagnostic)
