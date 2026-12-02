"""Apply row registration only to first-packet upright evidence."""

from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dual_target_continuation import install_base_geometry_hook
from first_packet_upright_conflict import FirstPacketUprightConflict
from first_packet_upright_policy import FirstPacketUprightDiagnostic, make_candidate as make_control
from multitarget_policy import configured
from row_registration import corrected_endpoints, estimate, row_features
from variable_neural_geometry import packet_indices


MIN_SHIFT_MM = .45


@lru_cache(maxsize=1)
def coefficients():
    path = Path(__file__).with_name("coefficients.json")
    return json.loads(path.read_text())["coefficients"]


@torch.inference_mode()
def registered_evidence(front, endpoints, presence_reader, posture_reader, planned, geometry):
    if len(planned) != 5:
        return None
    ids = list(planned)
    if min(geometry.presence[ids]) < .95 or min(geometry.upright[ids]) >= .99:
        return None
    features = row_features(front, endpoints, presence_reader.sampler, presence_reader.model)
    shift_mm = estimate(features, coefficients())
    if abs(shift_mm) < MIN_SHIFT_MM:
        return None
    corrected = corrected_endpoints(endpoints, shift_mm)
    patches, valid, _ = presence_reader.sampler.sample(front, corrected)
    if min(valid[ids]) < .95:
        return None
    tensor = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().float() / 255
    presence = presence_reader.model(tensor).sigmoid().numpy()
    upright = posture_reader.model(tensor).sigmoid().numpy()
    if (not all(np.isfinite(values[ids]).all() for values in (presence, upright))
            or min(presence[ids]) < .95 or min(upright[ids]) < .99):
        return None
    return shift_mm, SimpleNamespace(presence=presence, upright=upright)


class RegisteredFirstPacketConflict(FirstPacketUprightConflict):
    def __init__(self, controller, geometry, emit, initial_packet, evidence):
        self.initial_packet = initial_packet
        self.registered_evidence = evidence
        super().__init__(controller, geometry, emit)

    def act(self, observation, scene):
        if self.disabled or packet_indices(self.control) != self.initial_packet:
            return super().act(observation, scene)
        source_geometry = self.geometry
        self.geometry = self.registered_evidence
        try:
            return super().act(observation, scene)
        finally:
            self.geometry = source_geometry


class RegisteredPostureDiagnostic(FirstPacketUprightDiagnostic):
    def start(self, observation):
        super().start(observation)
        if self.first_packet_upright is None:
            return
        geometry = self.variable_geometry_helper
        operations = geometry.control.explicit_packet_adapter.operations
        if not operations:
            return
        planned = tuple(operations[0]["source"]["indices"])
        result = registered_evidence(
            observation["observation.images.front"], self.conditional_reader.last_endpoints,
            self.occupancy_reader, self.conditional_reader, planned, geometry,
        )
        if result is None:
            return
        shift_mm, evidence = result
        self.restore_first_packet_upright()
        self.first_packet_upright = RegisteredFirstPacketConflict(
            geometry.control, geometry, self.emit_neural, planned, evidence,
        )
        self.emit_neural({
            "event": "register_public_row_for_first_packet_posture",
            "row_shift_mm": shift_mm, "indices": list(planned),
            "original_minimum_upright": float(min(geometry.upright[list(planned)])),
            "registered_minimum_upright": float(min(evidence.upright[list(planned)])),
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(RegisteredPostureDiagnostic)
