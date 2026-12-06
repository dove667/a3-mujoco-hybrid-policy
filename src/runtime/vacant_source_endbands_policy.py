"""Measure packet end bands when public RGB confirms the adjacent rear slot is vacant."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control
from variable_neural_geometry import packet_indices


__all__ = ["make_candidate", "make_control"]

ALIGNMENT_STAGES = {"LOCAL_ALIGN", "XY_COARSE", "ALIGN_OBSERVE", "ALIGN_RETURN"}
REAR_AMBIGUOUS = "first, last, or rear-neighbour band ambiguous"
PRESENCE_MIN = 0.95
VACANCY_MAX = 0.05
MAX_XY_GRID_DRIFT_M = 0.002
CONSERVATIVE_CLEARANCE_M = 0.004


def rgb_support(probability, ids, rear):
    values = np.asarray(probability)[[*ids, rear]]
    return np.isfinite(values).all() and min(values[:-1]) >= PRESENCE_MIN and values[-1] <= VACANCY_MAX


def vacant_rear_geometry(estimate, obs, cameras, group, request):
    count = request["count"]
    # The native terminal-window model measures both end bands and omits the
    # assumed rear band. Only its local projection request uses the alias.
    result = estimate(obs, cameras, group, {**request, "source_start_index": 20 - count})
    if (result["state"] not in {"aligned", "correct"} or result["confidence"] < 0.8
            or result.get("visible_peak_count") != count):
        return None
    relative = result["relative_error_m"] + result["uncertainty_m"]
    aligned = (relative < (CONSERVATIVE_CLEARANCE_M - 0.001) / 2
               and result["opening_error_m"] < 0.0008 and abs(result["broad_error_m"]) < 0.003)
    return {
        **result, "state": "aligned" if aligned else "correct", "valid": aligned,
        "gap_width_m": CONSERVATIVE_CLEARANCE_M,
        "reason": "measured packet end bands with RGB-confirmed vacant rear slot",
    }


class VacantSourceEndBands:
    def __init__(self, controller, vision, reader, initial_presence, initial_grid, emit):
        self.control = controller
        self.vision = vision
        self.reader = reader
        self.initial_presence = np.asarray(initial_presence).copy()
        self.initial_grid = np.asarray(initial_grid).copy()
        self.emit = emit
        self.original = vision._v7_measure_local_alignment
        self.read_key = None
        self.last_read_step = None
        self.read_support = False
        self.reported = set()
        self.hook = self.measure
        vision._v7_measure_local_alignment = self.hook

    def restore(self):
        if self.vision._v7_measure_local_alignment is not self.hook:
            raise ValueError("Unexpected local source measurement wrapper")
        self.vision._v7_measure_local_alignment = self.original

    def eligible_window(self, observation, group, request):
        control = self.control
        ids = packet_indices(control)
        if (control.batch_index != 0 or len(control.slots) != 10
                or request.get("stage", "").upper() not in ALIGNMENT_STAGES
                or not ids or len(ids) != 4 or ids[-1] % 20 == 19
                or request.get("count") != len(ids)
                or request.get("source_start_index") != ids[0] % 20
                or request.get("source_column") != ids[0] // 20 + 1
                or tuple(group.get("indices", ())) != ids
                or control._alignment_attempt_views < 1 or self.vision.source_disturbed):
            return None
        pads = np.asarray(observation["observation.force"])[12:14]
        if not np.isfinite(pads).all() or max(pads) >= 0.12:
            return None
        rear = ids[-1] + 1
        return ids if rgb_support(self.initial_presence, ids, rear) else None

    def current_rgb_support(self, observation, ids):
        step = self.vision.step
        key = ids, tuple(np.round(np.asarray(observation["observation.eef_pose"])[:3], 3))
        if (key != self.read_key or self.last_read_step is None
                or not 0 <= step - self.last_read_step <= 3):
            probability = self.reader.read(observation)
            drift = np.linalg.norm((self.reader.last_endpoints - self.initial_grid).reshape(2, 2), axis=1)
            self.read_support = (
                np.isfinite(drift).all() and max(drift) <= MAX_XY_GRID_DRIFT_M
                and rgb_support(probability, ids, ids[-1] + 1)
            )
            self.read_key = key
            self.last_read_step = step
        return self.read_support

    def measure(self, observation, cameras, group, request):
        native = self.original(observation, cameras, group, request)
        if native["state"] != "unknown" or native.get("reason") != REAR_AMBIGUOUS:
            return native
        ids = self.eligible_window(observation, group, request)
        if ids is None or not self.current_rgb_support(observation, ids):
            return native
        result = vacant_rear_geometry(self.original, observation, cameras, group, request)
        if result is None:
            return native
        report_key = ids, result["state"]
        if report_key not in self.reported:
            self.reported.add(report_key)
            self.emit({
                "event": "measure_source_end_bands_with_vacant_rear",
                "controller_step": self.control.total_steps,
                "source_slots": list(ids), "rear_slot": ids[-1] + 1,
                "measurement_id": result["measurement_id"],
                "state": result["state"], "relative_error_m": result["relative_error_m"],
                "clearance_policy_bound_m": CONSERVATIVE_CLEARANCE_M,
            })
        return result


class VacantSourceEndBandsDiagnostic(RegisteredPostureDiagnostic):
    end_band_hook = None

    def restore_end_band_hook(self):
        if self.end_band_hook is not None:
            self.end_band_hook.restore()
            self.end_band_hook = None

    def reset(self, context):
        self.restore_end_band_hook()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None:
            self.end_band_hook = VacantSourceEndBands(
                geometry.control, self.inner.vision, self.occupancy_reader,
                geometry.presence, geometry.endpoints, self.emit_neural,
            )

    def close(self):
        self.restore_end_band_hook()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(VacantSourceEndBandsDiagnostic)
