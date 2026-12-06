"""Cross-check a broad near-view tilt against fresh independent RGB evidence."""

import os

import numpy as np

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


def shifted_sparse_packet(slots, reserved, completed, presence, upright, threshold):
    """Return the neighboring three-slot window when it explains the remaining inventory."""
    scores = (np.asarray(presence), np.asarray(upright))
    if any(p.shape != (80,) or not np.isfinite(p).all() for p in scores):
        return None
    occupied = set(np.flatnonzero(presence >= threshold))
    if occupied.intersection(completed) or set(np.flatnonzero(presence > .05)) != occupied:
        return None
    for shift in (-1, 1):
        shifted = [int(slot) + shift for slot in slots]
        if any(slot < 0 or slot >= 80 or slot // 20 != slots[0] // 20 for slot in shifted):
            continue
        if (not reserved.intersection(shifted)
                and not set(shifted).intersection(completed)
                and occupied == set(shifted) | reserved
                and min(upright[shifted]) >= .99):
            return shifted
    return None


class SparseNearPostureTrial(CombinedRecoveryPolicy):
    posture_hooks = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is None or len(geometry.control.slots) != 20:
            return
        adapter = geometry.control.explicit_packet_adapter
        planned = [slot for operation in adapter.operations for slot in operation["source"]["indices"]]
        known = set(np.flatnonzero(geometry.presence >= geometry.presence_threshold))
        if adapter.initial_count == 0 and len(planned) == len(known) == 20 and set(planned) == known:
            self.install_posture_hooks(geometry)

    def install_posture_hooks(self, geometry):
        control = geometry.control
        original_refresh = geometry.refresh
        original_near_update = control._near_group_update
        independent_reader = None
        evidence = {}

        def shift_before_refresh(observation, endpoints, presence, upright, slots):
            nonlocal independent_reader
            adapter = control.explicit_packet_adapter
            source = adapter.operation()["source"]
            if (slots is None or len(slots) != 3 or tuple(source["indices"]) != slots
                    or control.stage != "SELECT" or control.current_report is not None
                    or control.ledger["attempts"] or min(presence[list(slots)]) > .05
                    or not geometry.can_refresh(observation)):
                return None
            future_slots = {
                slot for op in adapter.operations[control.batch_index + 1:]
                for slot in op["source"]["indices"]
            }
            if independent_reader is None:
                independent_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            independent = np.asarray(independent_reader.read(observation))
            shifted = shifted_sparse_packet(
                slots, future_slots, set(control.completed_indices), presence, independent,
                geometry.presence_threshold,
            )
            if shifted is None:
                return None
            posture = np.asarray(upright).copy()
            posture[shifted] = np.maximum(posture[shifted], independent[shifted])
            ledger = control.ledger
            old_indices = ledger["planned_indices"]
            ledger["planned_indices"] = shifted
            try:
                accepted = original_refresh(observation, endpoints, presence, posture)
            except Exception:
                ledger["planned_indices"] = old_indices
                raise
            if not accepted:
                ledger["planned_indices"] = old_indices
                return False
            source.update(indices=shifted.copy(), start=shifted[0] % 20,
                          confidence=float(min(presence[shifted])))
            self.emit_neural({
                "event": "shift_sparse_packet_to_match_public_inventory",
                "batch": control.batch_index,
                "previous_indices": list(slots),
                "new_indices": shifted,
                "independent_upright": independent[shifted].tolist(),
            })
            return True

        def refresh(observation, endpoints, presence, upright):
            nonlocal independent_reader
            slots = packet_indices(control)
            shifted = shift_before_refresh(observation, endpoints, presence, upright, slots)
            if shifted is not None:
                return shifted
            key = (control.batch_index, slots)
            if (
                slots is not None and len(slots) == 4 and key not in evidence
                and min(presence[list(slots)]) >= geometry.presence_threshold
                and min(upright[list(slots)]) >= geometry.upright_threshold
                and geometry.can_refresh(observation)
            ):
                if independent_reader is None:
                    independent_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
                confidence = np.asarray(independent_reader.read(observation))[list(slots)]
                evidence[key] = (control.total_steps, confidence)
            return original_refresh(observation, endpoints, presence, upright)

        def near_update(observation, scene):
            slots = packet_indices(control)
            sample = evidence.get((control.batch_index, slots))
            group = control._group(scene)
            report = control.current_report or {}
            if (sample is None or group is None or report.get("attempt") != 1
                    or control.total_steps - sample[0] > 90):
                return original_near_update(observation, scene)
            rotation = np.asarray(group.get("rotation"), dtype=float)
            if (
                not group.get("tilt_verified")
                or not (group.get("geometry_version") or {}).get("source_broad_only")
                or rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.all((sample[1] >= .99) & (sample[1] <= 1))
            ):
                return original_near_update(observation, scene)
            tilt_deg = float(np.degrees(np.arccos(np.clip(abs(rotation[2, 2]), 0, 1))))
            if tilt_deg < 15:
                return original_near_update(observation, scene)

            # The native geometry update keeps the measured center and uses yaw only.
            upright_group = {**group, "tilt_verified": False}
            accepted = original_near_update(observation, {**scene, "group": upright_group})
            if accepted:
                self.emit_neural({
                    "event": "retain_upright_during_sparse_near_update",
                    "batch": control.batch_index,
                    "slots": [int(slot) for slot in slots],
                    "broad_tilt_deg": tilt_deg,
                    "independent_upright": sample[1].tolist(),
                    "observation_age_steps": control.total_steps - sample[0],
                })
            return accepted

        geometry.refresh = refresh
        control._near_group_update = near_update
        self.posture_hooks = (geometry, original_refresh, refresh, original_near_update, near_update)

    def restore_posture_hooks(self):
        if self.posture_hooks is None:
            return
        geometry, original_refresh, refresh, original_near_update, near_update = self.posture_hooks
        if geometry.refresh is not refresh or geometry.control._near_group_update is not near_update:
            raise RuntimeError("Unexpected near-posture hook replacement")
        geometry.refresh = original_refresh
        geometry.control._near_group_update = original_near_update
        self.posture_hooks = None

    def reset(self, context):
        self.restore_posture_hooks()
        super().reset(context)

    def close(self):
        self.restore_posture_hooks()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseNearPostureTrial)
