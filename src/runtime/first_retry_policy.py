"""Factor the source-grid X prediction and first-attempt source-window retry."""
import grid_anchor_policy as grid
import large_upright_policy as proposal
from first_source_retry import FirstSourceRetryWindows
from public_controller_readout import policy_controller


class FirstRetryDiagnostic(grid.GridAnchorDiagnostic):
    retry_first = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if (not self.retry_first or not self.started
            or self.events[0]["capacity"] != 20
            or getattr(self, "first_source_retry", None) is not None):
            return
        replanned = any(e.get("event") == "initial_rgb_large_source_replan"
                        and e.get("installed") is True for e in self.events)
        if not replanned:
            return
        probability = next((e["probability"] for e in self.events
                            if e.get("event") == "initial_rgb_source_occupancy"), None)
        control = policy_controller(self)
        if probability is None or control is None:
            return
        self.first_source_retry = FirstSourceRetryWindows(
            control, probability, self.events.append)

    def close(self):
        helper = getattr(self, "first_source_retry", None)
        if helper is not None:
            helper.restore()
            self.first_source_retry = None
        super().close()


def configured(grid_x, retry_first):
    FirstRetryDiagnostic.replace_x = grid_x
    FirstRetryDiagnostic.retry_first = retry_first
    return proposal.make_policy(FirstRetryDiagnostic)


def make_control():
    return configured(False, False)


def make_grid():
    return configured(True, False)


def make_retry():
    return configured(False, True)


def make_grid_retry():
    return configured(True, True)
