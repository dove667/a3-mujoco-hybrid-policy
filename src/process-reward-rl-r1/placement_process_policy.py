"""Keep the placement actor unchanged and add an explicit native step to its log events."""
import large_upright_policy as proposal
from placement_residual_policy import PlacementResidualDiagnostic


class ProcessPlacementDiagnostic(PlacementResidualDiagnostic):
    def reset(self, context):
        self.native_step = 0
        super().reset(context)

    def emit_process_decision(self, event):
        self.events.append({**event, 'native_step': self.native_step})

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.placement_offset is not None:
            self.placement_offset.emit = self.emit_process_decision

    def act(self, observation, task=''):
        try:
            return super().act(observation, task)
        finally:
            self.native_step += 1


def make_candidate():
    return proposal.make_policy(ProcessPlacementDiagnostic)
