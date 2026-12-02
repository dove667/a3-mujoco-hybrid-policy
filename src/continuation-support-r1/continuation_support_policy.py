"""Allow one near-limit observation to corroborate a strict continuation measurement."""

import numpy as np

from continuation_batch_policy_r2 import ContinuationBatchDiagnostic, ContinuationBatchProbe
from continuation_gap_policy import configured, install_base_geometry_hook
from continuation_gap_probe import trusted_measurement, within


STRICT_RELATIVE_ERROR_M = .0013
SUPPORT_RELATIVE_ERROR_M = .0015


def corroborates_near_limit(local):
    error = local.get("relative_error_m")
    if not within(error, STRICT_RELATIVE_ERROR_M, SUPPORT_RELATIVE_ERROR_M):
        return False
    # Reuse all original checks except their tighter cap on relative error.
    return error > STRICT_RELATIVE_ERROR_M and trusted_measurement(
        {**local, "relative_error_m": STRICT_RELATIVE_ERROR_M}
    )


class ContinuationSupportProbe(ContinuationBatchProbe):
    def __init__(self, controller, emit):
        self.corroboration = None
        super().__init__(controller, emit)

    def alignment_now(self, observation, scene):
        prior_scope = self.scope
        local = super().alignment_now(observation, scene)
        if self.scope != prior_scope:
            self.corroboration = None
        if corroborates_near_limit(local):
            self.corroboration = {
                "id": local["measurement_id"],
                "step": self.control.total_steps,
                "position": np.asarray(observation["observation.eef_pose"][:3]).copy(),
                "gap": local["gap_width_m"],
                "opening": local["recommended_opening"],
                "relative_error_m": local["relative_error_m"],
            }
        return local

    def supporting_pair(self):
        if self.corroboration is None or len(self.recent) != 1:
            return None
        near, strict = self.corroboration, self.recent[0]
        if near["step"] < strict["step"] and near["id"] != strict["id"]:
            return near, strict
        return None

    def request(self, observation, scene):
        support = self.supporting_pair()
        if support is None:
            return super().request(observation, scene)

        near, _ = support
        count = len(self.probed_attempts)
        self.recent.appendleft(near)
        try:
            result = super().request(observation, scene)
        finally:
            self.recent.popleft()
        if len(self.probed_attempts) > count:
            self.emit({
                "event": "accept_corroborating_alignment_measurement",
                "batch": self.control.batch_index,
                "controller_step": self.control.total_steps,
                "corroborating_measurement": str(near["id"]),
                "relative_error_m": near["relative_error_m"],
                "maximum_relative_error_m": SUPPORT_RELATIVE_ERROR_M,
            })
        return result


class ContinuationSupportDiagnostic(ContinuationBatchDiagnostic):
    def start(self, observation):
        super().start(observation)
        if self.continuation_probe is not None:
            self.restore_continuation_probe()
            self.continuation_probe = ContinuationSupportProbe(self.inner.controller, self.emit_neural)


def make_candidate():
    install_base_geometry_hook()
    return configured(ContinuationSupportDiagnostic)
