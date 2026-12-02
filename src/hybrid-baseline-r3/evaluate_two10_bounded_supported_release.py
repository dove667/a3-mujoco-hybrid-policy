"""Limit opening during a support-triggered release, using measured jaw separation."""

import sys

import evaluate_cross_column as evaluation
from evaluate_two10_supported_release import SupportedRelease
from v10_leaves_17e0363838a9.two10_inner.rule_controller import gap_from_opening, opening_from_gap


class BoundedSupportedRelease(SupportedRelease):
    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        controller = self.controller
        if self.early_release and controller.stage == "OPEN" and controller._release_goal == 1.0:
            opening = float(observation["observation.state"][7])
            command = opening_from_gap(gap_from_opening(opening) + 0.0145)
            controller._release_goal = command
            controller.opening = command
            self.log("bounded_release_at_support", measured_opening=opening, release_opening=command)
        return super().pause_transport(observation, target, rotation, *args, **kwargs)


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {"baseline": SupportedRelease, "candidate": BoundedSupportedRelease}[variant]
    evaluation.main()
