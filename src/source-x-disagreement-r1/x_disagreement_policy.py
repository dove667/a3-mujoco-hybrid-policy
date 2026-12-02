"""Factor source-X model disagreement and public-failure recovery."""
import first_retry_policy as parent
from disagreement_grid_x import DisagreementGridXAnchor
from grid_anchor_policy import find_legacy_anchor
from public_controller_readout import policy_controller
from public_retry_scope import install_public_failure_retry


class DisagreementDiagnostic(parent.FirstRetryDiagnostic):
    replace_x=True
    retry_first=True
    expand_retry=False

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.expand_retry:
            install_public_failure_retry(self,policy_controller(self))
        if (not self.started or self.events[0]["capacity"]!=20
                or getattr(self,"grid_x_anchor",None) is not None
                or self.large_initial_endpoints is None):
            return
        probability=next(
            (e["probability"] for e in self.events
             if e.get("event")=="initial_rgb_source_occupancy"),
            None,
        )
        anchor=find_legacy_anchor(self.inner)
        if anchor is None or probability is None:
            return
        self.grid_x_anchor=DisagreementGridXAnchor(
            anchor,self.large_initial_endpoints,probability,self.events.append,
        )
        self.events.append({
            "event":"install_source_x_disagreement_fallback",
            "disagreement_threshold_m":.008,"retained_x_bound_m":.008,
            "presence_threshold":.95,
            "scope":"Original replan behavior retained; fallback only for inconsistent RGB X predictors",
        })


class DisagreementAndRetryDiagnostic(DisagreementDiagnostic):
    expand_retry=True


def make_control():
    return parent.make_grid_retry()


def make_retry():
    from retry_scope_policy import make_candidate
    return make_candidate()


def make_x():
    return parent.proposal.make_policy(DisagreementDiagnostic)


def make_both():
    return parent.proposal.make_policy(DisagreementAndRetryDiagnostic)
