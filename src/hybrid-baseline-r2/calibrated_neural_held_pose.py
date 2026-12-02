"""Keep the existing pose estimators while aligning their public slip evidence."""

import numpy as np
from reference_held_pose_model import ARCHITECTURE
from reference_neural_held_pose import NeuralHeldPose
from slip_handoff import SlipHandoff


class CalibratedNeuralHeldPose(NeuralHeldPose):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.handoff = SlipHandoff()
        self.last_mode = None

    def estimate(self, observation, request):
        raw_scene = self.original(observation, request)
        proposed_scene = self.estimate_scene(raw_scene, observation, request)
        control = self.actor.controller
        raw = raw_scene.get("held") or {}
        proposed = proposed_scene.get("held") or {}
        if (self.reference.eef is None or control._repairing
                or (control.current_report or {}).get("grasp_verified") is not True
                or request.get("stage") not in {"TRIAL_LIFT", "LIFT", "TRANSPORT", "PLACE"}
                or min(np.asarray(observation["observation.force"])[12:14]) < .25):
            self.handoff.clear()
            return proposed_scene
        neural = proposed.get("geometry_method") == ARCHITECTURE
        key = (control.batch_index, self.reference.generation, str(raw.get("geometry_generation")))
        held, event = self.handoff.apply(raw, proposed, key=key, step=control.total_steps,
            count=control.count, neural=neural, neural_anchor=None if self.anchor is None else self.anchor[0])
        if event is None:
            return proposed_scene
        mode = (key, event["mode"])
        if mode != self.last_mode:
            self.last_mode = mode
            self.emit(event)
        return {**proposed_scene, "held": held, "slip_m": held["slip_m"]}
