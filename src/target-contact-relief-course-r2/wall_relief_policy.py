"""Combine source-plane planning with bounded public-contact placement relief."""

import large_upright_policy as proposal
from source_plane_policy import SourcePlaneDiagnostic
from box_contact_relief import BoxXContactRelief


class ContactReliefDiagnostic(SourcePlaneDiagnostic):
    def reset(self, context):
        if getattr(self, "box_contact_relief", None) is not None:
            self.box_contact_relief.restore()
        self.box_contact_relief = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        anchor = getattr(self, "large_source_anchor", None)
        if anchor is not None and self.box_contact_relief is None:
            self.box_contact_relief = BoxXContactRelief(anchor.control, self.events.append)

    def act(self, observation, task=""):
        self.ensure_anchor()
        if self.box_contact_relief is not None:
            self.box_contact_relief.before_action(observation)
        return super().act(observation, task)

    def close(self):
        if getattr(self, "box_contact_relief", None) is not None:
            self.box_contact_relief.restore()
            self.box_contact_relief = None
        super().close()


def make_candidate():
    return proposal.make_policy(ContactReliefDiagnostic)
