"""Limit opening after sustained finger unloading during the second deposit."""

import json

import evaluate_integrated as evaluation
from evaluate_fast_hold_pinch import HoldFirstFive
from evaluate_unified_candidate import HighApproachSchedule


class ReleaseWidthPolicy(evaluation.IntegratedPolicy):
    def reset(self, context):
        super().reset(context)
        self.unloaded_steps = 0
        self.release_limited = False

    def second_deposit(self):
        geometry = getattr(self.policy, "geometry", None)
        if isinstance(geometry, HoldFirstFive):
            second = geometry.second
        elif isinstance(geometry, HighApproachSchedule) and geometry.later:
            second = geometry.later[0]
        else:
            return None
        return second.second_deposit if second is not None else None

    def act(self, observation, task=""):
        deposit = self.second_deposit()
        if deposit is not None and deposit.phase == "release" and not self.release_limited:
            pads = observation["observation.force"][12:14]
            self.unloaded_steps = self.unloaded_steps + 1 if max(pads) < .15 else 0
            if self.unloaded_steps >= 3:
                original = deposit.release_opening
                deposit.release_opening = min(original, deposit.opening)
                self.release_limited = True
                print(json.dumps({
                    "event": "release_width_limited",
                    "step": len(self.policy.trace),
                    "original_opening": original,
                    "limited_opening": deposit.release_opening,
                    "finger_force_n": pads.tolist(),
                }), flush=True)
        return super().act(observation, task)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = ReleaseWidthPolicy
    evaluation.main()
