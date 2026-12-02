"""Test recovery on visually consistent initial source plans."""
import first_retry_policy as parent
from public_controller_readout import policy_controller
from public_retry_scope import install_public_failure_retry


class PublicFailureRetryDiagnostic(parent.FirstRetryDiagnostic):
    replace_x = True
    retry_first = True

    def ensure_anchor(self):
        super().ensure_anchor()
        install_public_failure_retry(self, policy_controller(self))


def make_control():
    return parent.make_grid_retry()


def make_candidate():
    return parent.proposal.make_policy(PublicFailureRetryDiagnostic)
