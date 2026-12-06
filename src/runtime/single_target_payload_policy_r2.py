"""Keep new small-box payload feedback on confidently identified single targets."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from standard_payload_policy import StandardPayloadDiagnostic


class SingleTargetPayloadDiagnostic(StandardPayloadDiagnostic):
    def bind_standard_payload(self):
        prediction = next((
            event["refined"] for event in self.events
            if event.get("event") == "initial_public_target_scene"), None)
        if (prediction is None or prediction["instance_count"] != 1
                or prediction["count_probability"] < .95):
            self.standard_payload_eligible = False
            return
        helper = getattr(self, "standard_payload", None)
        leaf = getattr(self, "standard_payload_leaf", None)
        if helper is not None and helper.actor.controller is not leaf.controller:
            self.restore_standard_payload()
        super().bind_standard_payload()


def make_candidate():
    install_base_geometry_hook()
    return configured(SingleTargetPayloadDiagnostic)
