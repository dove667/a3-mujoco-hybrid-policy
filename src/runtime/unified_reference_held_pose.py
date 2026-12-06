"""Test public-reference neural payload geometry on the unified large-box branch."""

import os

from public_controller_readout import ControllerReadoutMixin, policy_controller
from reference_neural_held_pose import NeuralHeldPose, PublicGraspReference
from unified_source_window_policy import UnifiedSourceWindowPolicy


class UnifiedReferenceHeldPose(ControllerReadoutMixin, UnifiedSourceWindowPolicy):
    held_pose_factory = NeuralHeldPose

    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.reference = PublicGraspReference()
        self.auxiliary = None

    def start(self, observation):
        super().start(observation)
        if self.events[-1]["capacity"] == 20:
            self.auxiliary = self.held_pose_factory(self.inner.policy, self.reference,
                os.environ["A3_REFERENCE_HELD_WEIGHTS"], self.events.append)

    def act(self, observation, task=""):
        self.reference.before_action(observation)
        action = super().act(observation, task)
        control = policy_controller(self)
        if control is not None:
            self.reference.after_action_selection(observation, control.stage)
        return action

    def reset(self, context):
        super().reset(context)
        self.reference = PublicGraspReference()
        self.auxiliary = None

    def close(self):
        if getattr(self, "auxiliary", None) is not None:
            self.auxiliary.restore()
            self.auxiliary = None
        super().close()
