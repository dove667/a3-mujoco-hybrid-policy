"""Apply a bounded public source-row correction when all planned inventory is needed."""

import numpy as np
import source_xy_policy as source_xy
import torch
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_xy_prior import SourceXYPrior
from stable90_policy import Stable90Diagnostic, make_candidate as make_control

ROW_OFFSETS_M = np.linspace(-.004, .004, 17)
MIN_SHIFT_M = .00075
MAX_SHIFT_M = .003
MIN_POSTURE_GAIN = .05


def translate_row(endpoints, distance):
    axis = endpoints[2:] - endpoints[:2]
    direction = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    return endpoints + np.tile(direction * distance, 2)


@torch.inference_mode()
def posture_scores(reader, image, endpoints):
    patches, validity, _ = reader.sampler.sample(image, endpoints)
    tensor = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
    scores = reader.model(tensor).sigmoid().numpy()
    if scores.shape != (80,) or not np.isfinite(scores).all():
        raise ValueError("Invalid public source posture scores")
    scores[validity < .95] = .5
    return scores


def search_row_alignment(reader, image, endpoints, occupied):
    scans = []
    for offset in ROW_OFFSETS_M:
        shifted = translate_row(endpoints, offset)
        scores = posture_scores(reader, image, shifted)
        agreement = float(np.log(np.maximum(scores[occupied], 1e-6)).mean())
        scans.append((float(offset), agreement, shifted, scores))
    original = next(r for r in scans if r[0] == 0)
    best = max(scans, key=lambda row: (row[1], -abs(row[0])))
    gain = best[1] - original[1]
    if not MIN_SHIFT_M <= abs(best[0]) <= MAX_SHIFT_M + 1e-12 or gain < MIN_POSTURE_GAIN:
        return None
    return best[0], gain, best[2], best[3]


class SparseRowDiagnostic(Stable90Diagnostic):
    def start(self, observation):
        super().start(observation)
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None:
            return
        control = helper.control
        adapter = control.explicit_packet_adapter
        if adapter.initial_count or len(control.slots) not in (10, 20):
            return
        reserved = sorted(index for op in adapter.operations for index in op["source"]["indices"])
        occupied = np.flatnonzero(helper.presence >= .95)
        if len(reserved) != len(control.slots) or reserved != occupied.tolist():
            return
        result = search_row_alignment(self.conditional_reader, observation["observation.images.front"],
                                      helper.endpoints, occupied)
        if result is None:
            return
        shift, gain, endpoints, scores = result
        prior = SourceXYPrior(endpoints, helper.presence)
        helper.endpoints = endpoints.copy()
        helper.upright = scores.copy()
        for scope in self.front_grid_scopes:
            scope.endpoints = endpoints.copy()
        source_xy.ACTIVE_PRIOR = prior
        self.emit_neural({
            "event": "refine_public_sparse_source_row",
            "row_shift_m": shift, "mean_log_posture_gain": gain, "endpoints": endpoints.tolist(),
            "kept_source_reservations": reserved,
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseRowDiagnostic)
