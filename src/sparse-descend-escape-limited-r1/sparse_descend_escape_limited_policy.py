"""Probe-descend a publicly confirmed sparse group at most once per batch.

The frozen sparse-tail alignment candidate livelocks on an exact-inventory
large box: a two-cookie group whose wrist confidence stays near 0.25-0.42
never reaches the native 0.45 force-guided probe gate, while every SELECT
resets the near-view ladder. The controller then recirculates the same views
until the step budget expires, never attempting a grasp on that batch.

The escape fires only when the public initial RGB occupancy already confirms
every planned slot of the current batch, the near-view ladder is exhausted,
several full recovery cycles have failed without carrying, no contact is
present and a low-confidence group is still visible. Each batch gets at most
one probe: r3 showed the first escape of a batch produced the only extra
successful transfer, while 16 further escapes in the next batch only caused
force-limit retreats. A failed close returns through the native recovery path.
"""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from public_controller_readout import policy_controller
from multitarget_policy import configured
from sparse_tail_endbands_policy_r2 import SparseTailEndBandsDiagnostic


MIN_PUBLIC_PRESENCE = 0.95
MIN_GROUP_CONFIDENCE = 0.25
NATIVE_FORCE_GUIDED_GATE = 0.45
ESCAPE_MIN_RECOVERIES = 3
ESCAPE_MAX_TOUCH_N = 0.12
ESCAPE_MAX_PER_BATCH = 1
OCCUPANCY_EVENT = "initial_rgb_source_occupancy"
LEDGER_HOLD_KEYS = ("held_indices", "taken_indices", "extracted_candidate_indices")


def public_occupancy(events):
    """Read the sealed public initial RGB occupancy vector from emitted events."""
    for row in events:
        if row.get("event") == OCCUPANCY_EVENT:
            probability = row.get("probability")
            if isinstance(probability, (list, tuple)) and probability:
                return [float(value) for value in probability]
    return None


def planned_presence(control, occupancy):
    """Public presence floor over the currently planned source slots."""
    if occupancy is None:
        return None
    indices = list((control.ledger or {}).get("planned_indices") or ())
    if not indices or len(set(indices)) != len(indices):
        return None
    if any(index < 0 or index >= len(occupancy) for index in indices):
        return None
    values = [occupancy[index] for index in indices]
    return min(values), max(values), indices


def escape_decision(control, scene, touch, occupancy, used=0):
    """Return audit fields when public evidence allows one probe descend."""
    if used >= ESCAPE_MAX_PER_BATCH:
        return None
    if getattr(control, "_alignment_attempt_views", 0) < 2:
        return None
    if getattr(control, "_source_recovery_count", 0) < ESCAPE_MIN_RECOVERIES:
        return None
    if getattr(control, "_carrying_recovery", False):
        return None
    ledger = control.ledger or {}
    if any(ledger.get(key) for key in LEDGER_HOLD_KEYS):
        return None
    forces = np.asarray(touch, dtype=float).reshape(-1)
    if forces.size == 0 or float(forces.max()) >= ESCAPE_MAX_TOUCH_N:
        return None
    group = control._group(scene)
    if group is None or group.get("center") is None:
        return None
    confidence = float(group.get("confidence", 0.0) or 0.0)
    if not (MIN_GROUP_CONFIDENCE <= confidence < NATIVE_FORCE_GUIDED_GATE):
        return None
    presence = planned_presence(control, occupancy)
    if presence is None or presence[0] < MIN_PUBLIC_PRESENCE:
        return None
    return {
        "group_indices": list(presence[2]),
        "group_confidence": confidence,
        "public_presence": presence[0],
        "recovery_count": int(control._source_recovery_count),
        "attempt_views": int(control._alignment_attempt_views),
    }


class SparsePublicDescendEscapeLimitedDiagnostic(SparseTailEndBandsDiagnostic):
    def start(self, observation):
        super().start(observation)
        controller = policy_controller(self)
        original = getattr(controller, "_request_alignment_observation", None)
        if (controller is None or original is None
                or getattr(controller, "_public_descend_escape_installed", False)):
            return
        cached = [None]
        used = {}
        emit = self.emit_neural

        def request(obs, scene):
            if cached[0] is None:
                cached[0] = public_occupancy(self.events)
            occupancy = cached[0]
            if occupancy is None:
                return original(obs, scene)
            batch = int(controller.batch_index)
            decision = escape_decision(controller, scene, controller._touch(obs), occupancy,
                                      used.get(batch, 0))
            if decision is None:
                return original(obs, scene)
            if controller.current_report is not None:
                controller.current_report.update(
                    alignment_verified=False,
                    alignment_mode="public_confirmed_force_guided_probe",
                    escape_group_confidence=decision["group_confidence"],
                    escape_recovery_count=decision["recovery_count"],
                    escape_public_presence=decision["public_presence"],
                )
            used[batch] = used.get(batch, 0) + 1
            emit({
                "event": "public_confirmed_low_confidence_descend",
                "batch_index": int(controller.batch_index),
                "planned_indices": decision["group_indices"],
                "group_confidence": decision["group_confidence"],
                "public_presence": decision["public_presence"],
                "source_recovery_count": decision["recovery_count"],
                "alignment_attempt_views": decision["attempt_views"],
                "controller_step": int(controller.total_steps),
                "escape_in_batch": used[batch],
            })
            controller._advance("DESCEND")

        controller._request_alignment_observation = request
        controller._public_descend_escape_installed = True


def make_candidate():
    install_base_geometry_hook()
    return configured(SparsePublicDescendEscapeLimitedDiagnostic)
