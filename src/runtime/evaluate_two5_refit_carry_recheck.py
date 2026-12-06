"""Try independent RGB fit starts inside the existing second stationary recheck."""

from collections import deque

import numpy as np
from evaluate_two5_repeat_carry_recheck import RepeatCarryRecheck, RepeatCarryRecheckHybrid
from measure_recheck_view_fits import fit_held_view


class RefitCarryRecheck(RepeatCarryRecheck):
    def __init__(self, context, front_row):
        super().__init__(context, front_row)
        self.refit_samples = deque(maxlen=3)
        self.refit_pending = None

    def estimate(self, observation, request):
        scene = super().estimate(observation, request)
        pending = self.pending
        batch = self.controller.batch_index
        if pending is None or batch not in self.rechecked_again:
            return scene
        if pending is not self.refit_pending:
            self.refit_samples.clear()
            self.refit_pending = pending

        vision = self.policy.active.vision
        reference = vision.v6_held_reference
        image = observation.get("observation.images.left_wrist")
        if reference is None or image is None or self.stop_reason == "grip_changed":
            self.refit_samples.clear()
            return scene

        pads = self.controller._touch(observation)
        opening = float(observation["observation.state"][7])
        if not 1.1 <= min(pads) <= max(pads) <= 1.9 or abs(opening - pending["opening"]) > 0.0015:
            self.refit_samples.clear()
            return scene
        fitted = fit_held_view(vision, observation, np.asarray(image), reference[0])
        if not fitted["accepted"] or fitted["confidence"] < 0.72:
            self.refit_samples.clear()
            return scene
        center = np.asarray(fitted["center_tool"])
        if np.linalg.norm(center - reference[0]) > 0.004:
            self.refit_samples.clear()
            return scene
        self.refit_samples.append(center)
        if len(self.refit_samples) < self.refit_samples.maxlen:
            return scene
        spread = np.linalg.norm(np.ptp(self.refit_samples, axis=0))
        if spread > 0.0012:
            return scene

        vision.v6_held_reference = (np.mean(self.refit_samples, axis=0), reference[1])
        self.controller._slip_exceedances = 0
        self.pending = None
        self.stop_reason = None
        self.log("carry_refit_resumed", spread_mm=float(1000 * spread), confidence=float(fitted["confidence"]))
        held = scene.get("held") or {}
        return {**scene, "held": {**held, "slip_m": 0.0}}


class RefitCarryRecheckHybrid(RepeatCarryRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, RepeatCarryRecheck):
            self.close()
            self.controller = RefitCarryRecheck(context, lambda: self.initial_y)
            self.policy = self.controller
