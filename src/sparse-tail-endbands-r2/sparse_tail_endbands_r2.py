"""Re-measure the reserved triplet after its own adjacent singleton release."""

import numpy as np

from source_x_bound import grid_group_xy
from vacant_source_endbands_policy import (
    ALIGNMENT_STAGES,
    PRESENCE_MIN,
    REAR_AMBIGUOUS,
    VacantSourceEndBands,
    rgb_support,
    vacant_rear_geometry,
)


MAXIMUM_VIEW_AGE_STEPS = 60
MAXIMUM_ENDPOINT_DRIFT_M = .006
MAXIMUM_BROAD_ERROR_M = .005
SOURCE_PITCH_M = .0088333333333333


def verified_singleton_release(report):
    release_state = report.get("release_state")
    if release_state == "valid":
        return True
    return (
        release_state == "unknown"
        and report.get("outcome") == "committed"
        and report.get("placement_verified") is True
        and report.get("count_verified") is True
        and report.get("observed_held_count") == 1
    )


def tail_window(control):
    adapter = control.explicit_packet_adapter
    if (control.batch_index != 1 or control.count != 3 or len(control.slots) != 20
            or adapter.initial_count != 0 or len(adapter.operations) < 2
            or getattr(control, "_carrying_recovery", False)
            or any(control.ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))):
        return None
    tail, packet = (tuple(operation["source"]["indices"]) for operation in adapter.operations[:2])
    if len(packet) != 3 or len(tail) != 1:
        return None
    first = packet[0]
    if packet != tuple(range(first, first + 3)) or tail != (first + 3,) or tail[0] // 20 != first // 20:
        return None
    released = any(
        row["batch_index"] == 0 and tuple(row.get("indices", ())) == tail
        and row.get("grasp_verified") is True and verified_singleton_release(row)
        and row.get("bilateral_contact_cleared") and row.get("actual_opening_reached")
        for row in control.batch_reports
    )
    return packet if released else None


class RetainedTailEndBands(VacantSourceEndBands):
    def __init__(self, geometry, vision, reader, emit):
        super().__init__(geometry.control, vision, reader, geometry.presence, geometry.endpoints, emit)
        self.geometry = geometry
        self.original_refresh = geometry.refresh
        self.refresh_hook = self.refresh
        self.high_view = None
        geometry.refresh = self.refresh_hook

    def restore(self):
        if self.geometry.refresh is not self.refresh_hook:
            raise ValueError("Unexpected source refresh wrapper")
        super().restore()
        self.geometry.refresh = self.original_refresh

    def refresh(self, observation, endpoints, presence, upright):
        ids = tail_window(self.control)
        self.high_view = None
        if ids is not None:
            rear = ids[-1] + 1
            original = self.initial_presence[[*ids, rear]]
            drift = np.linalg.norm((np.asarray(endpoints) - self.initial_grid).reshape(2, 2), axis=1)
            if (np.isfinite(original).all() and min(original) >= PRESENCE_MIN
                    and np.isfinite(drift).all() and max(drift) <= MAXIMUM_ENDPOINT_DRIFT_M
                    and rgb_support(presence, ids, rear)):
                self.high_view = ids, self.control.total_steps
                if ids not in self.reported:
                    self.reported.add(ids)
                    self.emit({"event": "confirm_tail_vacancy_from_public_refresh", "source_slots": list(ids),
                               "rear_slot": rear, "maximum_grid_drift_m": float(max(drift))})
        return self.original_refresh(observation, endpoints, presence, upright)

    def measure(self, observation, cameras, group, request):
        native = self.original(observation, cameras, group, request)
        if (native["state"] != "unknown" or native.get("reason") not in
                {REAR_AMBIGUOUS, "too few visible cookie top bands", "rear neighbour does not define a credible gap"}):
            return native
        ids = tail_window(self.control)
        if (ids is None or self.high_view is None or self.high_view[0] != ids
                or not 0 <= self.control.total_steps - self.high_view[1] <= MAXIMUM_VIEW_AGE_STEPS
                or request.get("stage", "").upper() not in ALIGNMENT_STAGES
                or request.get("count") != len(ids) or request.get("source_column") != ids[0] // 20 + 1
                or request.get("source_start_index") != ids[0] % 20
                or tuple(group.get("indices", ())) != ids):
            return native
        pads = np.asarray(observation["observation.force"])[12:14]
        if pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= .12:
            return native

        grid = self.initial_grid
        across = grid[2:] - grid[:2]
        cosine, sine = across / np.linalg.norm(across)
        center = grid_group_xy(grid, request["source_column"], request["source_start_index"], len(ids), SOURCE_PITCH_M)
        nominal = {**group, "center": np.r_[center, self.vision.scene.cookie_model_z_m],
                   "rotation": np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1.]]),
                   "confidence": 0.0}
        result = vacant_rear_geometry(self.original, observation, cameras, nominal, request)
        if result is None or not np.isfinite(result["broad_error_m"]) or abs(result["broad_error_m"]) > MAXIMUM_BROAD_ERROR_M:
            return native

        broad = result["broad_error_m"] * np.asarray(result["broad_axis_world"])
        result["correction_world"] = np.clip(np.asarray(result["correction_world"]) + broad, -.004, .004)
        report_key = ids, result["state"]
        if report_key not in self.reported:
            self.reported.add(report_key)
            self.emit({"event": "measure_retained_tail_triplet_endbands", "source_slots": list(ids),
                       "state": result["state"], "measurement_id": result["measurement_id"],
                       "relative_error_m": result["relative_error_m"], "broad_error_m": result["broad_error_m"]})
        return result
