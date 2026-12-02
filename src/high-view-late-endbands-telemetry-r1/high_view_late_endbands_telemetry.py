"""Inspect the actual near-view gates after high-view vacancy confirmation."""

from dual_target_continuation import install_base_geometry_hook
from high_view_late_endbands_policy import HighViewLateEndBands, HighViewLateEndBandsDiagnostic
from high_view_late_endbands_policy import make_candidate as make_control
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic
from vacant_source_endbands_policy import ALIGNMENT_STAGES
from variable_neural_geometry import packet_indices


MEASUREMENT_FIELDS = (
    "state", "reason", "confidence", "visible_peak_count", "relative_error_m",
    "opening_error_m", "broad_error_m", "gap_width_m",
)


class TraceLateEndBands(HighViewLateEndBands):
    def measure(self, observation, cameras, group, request):
        if self.high_view is None or request.get("stage", "").upper() not in ALIGNMENT_STAGES:
            return super().measure(observation, cameras, group, request)
        batch, slots, observed_step = self.high_view
        age = self.control.total_steps - observed_step
        if self.control.batch_index != batch or age < 0 or age > 80:
            return super().measure(observation, cameras, group, request)
        original = self.original
        observations = []

        def capture(obs, cam, packet, options):
            result = original(obs, cam, packet, options)
            observations.append({field: result.get(field) for field in MEASUREMENT_FIELDS})
            return result

        self.original = capture
        try:
            result = super().measure(observation, cameras, group, request)
        finally:
            self.original = original
        eligible = self.eligible_window(observation, group, request)
        control = self.control
        self.emit({
            "event": "trace_high_view_late_endband_gate",
            "controller_step": control.total_steps,
            "stage": request["stage"], "requested_start": request.get("source_start_index"),
            "requested_column": request.get("source_column"), "requested_count": request.get("count"),
            "group_slots": list(group.get("indices", [])), "planned_slots": packet_indices(control),
            "batch": batch, "high_view_age": age, "high_view_valid": self.current_rgb_support(observation, slots),
            "eligible": eligible is not None, "near_views": control._alignment_attempt_views,
            "touched_columns": sorted(self.touched_columns),
            "ledger": {name: list(control.ledger.get(name, []))
                       for name in ("held_indices", "taken_indices", "extracted_candidate_indices")},
            "measurements": observations,
        })
        return result


class TraceLateEndBandsDiagnostic(HighViewLateEndBandsDiagnostic):
    def start(self, observation):
        RegisteredPostureDiagnostic.start(self, observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = TraceLateEndBands(
                geometry, self.inner.vision, self.occupancy_reader, self.emit_neural,
            )


def make_candidate():
    install_base_geometry_hook()
    return configured(TraceLateEndBandsDiagnostic)
