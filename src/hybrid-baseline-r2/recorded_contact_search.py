"""Test a larger bounded public-force search after observed recontact failures."""

from executed_action_trace import ExecutedActionTraceMixin
from public_contact_insertion import ContactInsertion
from public_controller_readout import policy_controller
from unified_contact_insertion import UnifiedContactInsertion


class UnifiedContactSearch(UnifiedContactInsertion):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.insertion = ContactInsertion(max_attempts=6)

    def reset(self, context):
        super().reset(context)
        self.insertion = ContactInsertion(max_attempts=6)


class RecordedContactSearch(ExecutedActionTraceMixin, UnifiedContactSearch):
    pass


class RecordedSearchFirstPlacement(RecordedContactSearch):
    @property
    def finished(self):
        control = policy_controller(self)
        return super().finished or (control is not None and control.batch_index >= 1)

    @property
    def trace(self):
        return super().trace + [{"event": "diagnostic_prefix_only",
            "scope": "first placement only; bounded six-attempt search; not full evaluation"}]
