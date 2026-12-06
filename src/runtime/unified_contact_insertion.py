"""Evaluate tactile insertion on the frozen public-reference perception branch."""

from public_contact_insertion import ContactInsertion
from public_controller_readout import policy_controller
from unified_reference_held_pose import UnifiedReferenceHeldPose


class UnifiedContactInsertion(UnifiedReferenceHeldPose):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.insertion = ContactInsertion()

    def reset(self, context):
        super().reset(context)
        self.insertion = ContactInsertion()

    def act(self, observation, task=""):
        action = super().act(observation, task)
        control = policy_controller(self)
        if self.auxiliary is not None and control is not None:
            action, event = self.insertion.apply(observation, control, action)
            if event is not None:
                self.events.append(event)
        return action
