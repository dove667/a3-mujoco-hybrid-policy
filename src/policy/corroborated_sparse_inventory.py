"""Review one borderline inventory slot using a separate public RGB model."""

import os

import numpy as np

import borderline_inventory_policy as inventory
from dual_target_continuation import install_base_geometry_hook
from integrated_terminal_recovery import IntegratedSourceAndTargetRecovery
from multitarget_policy import configured
from upright_grid_runtime import UprightGridReader


class CorroboratedSparseInventory(IntegratedSourceAndTargetRecovery):
    def start(self, observation):
        original = inventory.propose

        def propose(probability, scene):
            existing = original(probability, scene)
            if existing is not None:
                return existing
            instances = scene["instances"]
            if len(instances) != 1 or instances[0]["desired_count_prediction"] != 10:
                return None
            scores = np.asarray(probability, dtype=float)
            ambiguous = np.flatnonzero((scores >= .85) & (scores < inventory.BORDERLINE_MIN))
            if len(ambiguous) != 1:
                return None
            slot = int(ambiguous[0])
            corroborated = scores.copy()
            corroborated[slot] = inventory.BORDERLINE_MIN
            if original(corroborated, scene) != slot:
                return None

            reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
            score = float(reader.read(observation)[slot])
            if not np.isfinite(score) or score < .95:
                return None
            self.emit_neural({
                "event": "corroborate_borderline_source_inventory",
                "slot": slot, "occupancy": float(scores[slot]), "upright": score,
            })
            return slot

        inventory.propose = propose
        try:
            super().start(observation)
        finally:
            inventory.propose = original


def make_candidate():
    install_base_geometry_hook()
    return configured(CorroboratedSparseInventory)
