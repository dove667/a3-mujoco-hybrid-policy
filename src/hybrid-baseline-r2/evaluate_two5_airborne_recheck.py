"""Recheck visual slip with the arm stationary before abandoning a loaded carry."""

import json
import sys

import numpy as np

import evaluate_cross_column as evaluation
from evaluate_two5_stable_local_alignment import StableLocalAlignment


SLIP_REASON = "measured object-to-tool translation changed by over 4 mm"


class SecondBatchCarryRecheck(StableLocalAlignment):
    def __init__(self, context):
        super().__init__(context)
        self.controller = self.policy.active.controller
        self.original_recovery = self.controller._start_source_recovery
        self.original_servo = self.controller._servo
        self.controller._start_source_recovery = self.check_before_recovery
        self.controller._servo = self.pause_transport
        self.pending = None
        self.used_batches = set()
        self.stop_reason = None
        self.hover_z = None

    def pause_transport(self, observation, target, rotation, *args, **kwargs):
        if self.pending is not None:
            return self.controller._hold(), False
        if self.controller.stage == "TRANSPORT":
            self.hover_z = float(target[2])
        return self.original_servo(observation, target, rotation, *args, **kwargs)

    def check_before_recovery(self, reason, carrying=False):
        controller = self.controller
        if reason != SLIP_REASON or not carrying or controller.stage != "TRANSPORT" or controller.batch_index != 1:
            self.pending = None
            return self.original_recovery(reason, carrying)
        if self.pending is not None:
            return
        observation = controller._obs
        pads = controller._touch(observation)
        wrist_z = float(observation["observation.eef_pose"][2])
        if (
            self.hover_z is None or abs(wrist_z - self.hover_z) > 0.020
            or controller.batch_index in self.used_batches
            or not 0.9 <= min(pads) <= max(pads) <= 4.0
        ):
            return self.original_recovery(reason, carrying)
        self.used_batches.add(controller.batch_index)
        self.pending = {"step": len(self.trace), "opening": float(observation["observation.state"][7]),
                        "samples": [], "last_id": None, "generation": None}
        self.stop_reason = None
        self.log("carry_recheck_started")

    def estimate(self, observation, request):
        if self.pending is None:
            return super().estimate(observation, request)
        scene = super().estimate(observation, {**request, "held_reobserve": True})
        state = self.pending
        pads = self.controller._touch(observation)
        opening = float(observation["observation.state"][7])
        if not 0.9 <= min(pads) <= max(pads) <= 4.0 or abs(opening - state["opening"]) > 0.002:
            self.stop_reason = "grip_changed"
            return scene
        held = scene.get("held") or {}
        center, rotation = held.get("center_tool"), held.get("rotation_tool")
        identifier = held.get("measurement_id")
        if (
            held.get("measurement_current") is True and identifier is not None and identifier != state["last_id"]
            and center is not None and rotation is not None
        ):
            generation = held.get("geometry_generation")
            if generation != state["generation"]:
                state["samples"].clear()
                state["generation"] = generation
            state["last_id"] = identifier
            state["samples"].append((np.asarray(center).copy(), np.asarray(rotation).copy()))
        samples = state["samples"]
        if len(samples) >= 3:
            centers = np.stack([sample[0] for sample in samples[-3:]])
            spread = float(np.linalg.norm(np.ptp(centers, axis=0)))
            self.log("carry_recheck_measurement", spread_mm=1000 * spread)
            if spread <= 0.0015:
                self.policy.active.vision.v6_held_reference = (centers.mean(axis=0), samples[-1][1])
                self.controller._slip_exceedances = 0
                self.pending = None
                self.log("carry_recheck_resumed", spread_mm=1000 * spread)
                return {**scene, "held": {**held, "slip_m": 0.0}}
        if len(self.trace) - state["step"] >= 6:
            self.stop_reason = "insufficient_fresh_views" if len(samples) < 3 else "payload_pose_not_stable"
        return {**scene, "held": {**held, "slip_m": 0.003}}

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.pending is not None and self.stop_reason is not None:
            self.pending = None
            self.original_recovery(SLIP_REASON, carrying=True)
            action = self.controller._hold()
            self.trace[-1].update(phase=self.controller.stage, action=action.tolist())
            self.log("carry_recheck_aborted", reason=self.stop_reason)
        return action

    def log(self, event, **fields):
        print(json.dumps({"event": event, "step": len(self.trace),
                          "batch": self.controller.batch_index, **fields}), flush=True)


if __name__ == "__main__":
    variant = sys.argv.pop(1)
    evaluation.CrossColumnVisual = {"baseline": StableLocalAlignment, "candidate": SecondBatchCarryRecheck}[variant]
    evaluation.main()
