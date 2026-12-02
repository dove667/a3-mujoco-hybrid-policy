"""Use a clear high public view to validate the rear slot before wrist alignment."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from late_vacant_source_endbands_policy import (
    LateVacantSourceEndBands,
    LateVacantSourceEndBandsDiagnostic,
    make_candidate as make_control,
)
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic
from vacant_source_endbands_policy import MAX_XY_GRID_DRIFT_M, rgb_support
from variable_neural_geometry import packet_indices


MAX_HIGH_VIEW_AGE_STEPS = 60


class HighViewLateEndBands(LateVacantSourceEndBands):
    def __init__(self, geometry, vision, reader, emit):
        super().__init__(geometry.control, vision, reader, geometry.presence, geometry.endpoints, emit)
        self.geometry = geometry
        self.original_refresh = geometry.refresh
        self.refresh_hook = self.refresh
        self.high_view = None
        geometry.refresh = self.refresh_hook

    def restore(self):
        if self.geometry.refresh is not self.refresh_hook:
            raise ValueError("Unexpected high-view geometry wrapper")
        super().restore()
        self.geometry.refresh = self.original_refresh

    def refresh(self, observation, endpoints, presence, upright):
        control = self.control
        ids = packet_indices(control)
        adapter = control.explicit_packet_adapter
        if (ids and len(ids) == 2 and ids[-1] % 20 != 19 and control.batch_index >= 2
                and control.batch_index == len(adapter.operations) - 1
                and ids[0] // 20 + 1 not in self.touched_columns):
            rear = ids[-1] + 1
            drift = np.linalg.norm((np.asarray(endpoints) - self.initial_grid).reshape(2, 2), axis=1)
            if (np.isfinite(drift).all() and max(drift) <= MAX_XY_GRID_DRIFT_M
                    and rgb_support(self.initial_presence, ids, rear) and rgb_support(presence, ids, rear)):
                if self.high_view is None:
                    self.emit({
                        "event": "confirm_high_public_vacancy_for_late_pair",
                        "source_slots": list(ids), "rear_slot": rear, "batch": control.batch_index,
                        "maximum_grid_drift_m": float(max(drift)),
                        "high_view_motor": control.total_steps,
                    })
                self.high_view = (control.batch_index, ids, control.total_steps)
            else:
                self.high_view = None
        return self.original_refresh(observation, endpoints, presence, upright)

    def current_rgb_support(self, observation, ids):
        if self.high_view is None:
            return False
        batch, high_ids, step = self.high_view
        return (batch == self.control.batch_index and high_ids == ids
                and 0 <= self.control.total_steps - step <= MAX_HIGH_VIEW_AGE_STEPS
                and ids[0] // 20 + 1 not in self.touched_columns)


class HighViewLateEndBandsDiagnostic(LateVacantSourceEndBandsDiagnostic):
    def start(self, observation):
        RegisteredPostureDiagnostic.start(self, observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = HighViewLateEndBands(
                geometry, self.inner.vision, self.occupancy_reader, self.emit_neural,
            )


def make_candidate():
    install_base_geometry_hook()
    return configured(HighViewLateEndBandsDiagnostic)
