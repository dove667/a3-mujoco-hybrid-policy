"""Repeat a current source fit before resuming a blocked small-box singleton."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from frozen_integrated_fill_policy_r3 import FrozenIntegratedTransportDiagnostic
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from variable_neural_geometry import packet_indices
from v10_leaves_17e0363838a9.two5_source1.e_source_view import source_evidence


class LateSingletonRefit:
    """Request bounded refits and consume only a newly resolved, associated fit."""

    def __init__(self, geometry, emit):
        self.geometry = geometry
        self.control = geometry.control
        self.emit = emit
        self.original_request = self.control.perception_request
        self.original_act = self.control.act
        self.request_wrapper = self.request
        self.action_wrapper = self.act
        self.used_batches = set()
        self.control.perception_request = self.request_wrapper
        self.control.act = self.action_wrapper

    def restore(self):
        if (self.control.perception_request is not self.request_wrapper
                or self.control.act is not self.action_wrapper):
            raise ValueError("Unexpected singleton refit hook order")
        self.control.perception_request = self.original_request
        self.control.act = self.original_act

    def candidate_slot(self):
        control = self.control
        geometry = self.geometry
        if (
            control.stage != "SELECT" or control.phase_steps not in (0, 6, 12)
            or control.count != 1 or control.batch_index < 1
            or control.batch_index in self.used_batches or control.remaining_steps < 300
            or control.current_report is not None or not control.completed_indices
            or control.explicit_packet_adapter.initial_count != 0
            or geometry.last_prediction_batch != control.batch_index
            or not control._e_source_view_required or not control._source_view_history
            or control._source_view_active_packet is not None
            or control._source_reassociation_pending is not None
            or getattr(control, "_carrying_recovery", False)
            or any(control.ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))
        ):
            return None
        slots = packet_indices(control)
        if slots is None:
            return None
        slot, = slots
        if (
            slot in control.completed_indices or slot // 20 + 1 in geometry.blocked_columns
            or geometry.presence[slot] < geometry.presence_threshold
            or geometry.upright[slot] < geometry.upright_threshold
        ):
            return None
        return slot

    def request(self):
        request = self.original_request()
        if self.candidate_slot() is not None:
            request["force_refit"] = True
        return request

    def resolved(self, observation, scene, slot):
        control = self.control
        group = scene.get("group") or {}
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            tuple(group.get("indices") or ()) != (slot,)
            or (scene.get("target_box") or {}).get("center") is None
            or (scene.get("held") or {}).get("currently_held") is True
            or observation.get("safety_stop", False)
            or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= 0.12
        ):
            return None
        evidence = source_evidence(scene, 1)
        if (not evidence["resolved"] or evidence["measurement_id"] is None
                or evidence["measurement_step"] not in (control.total_steps, control.total_steps + 1)):
            return None
        column, row = divmod(slot, 20)
        expected = grid_group_xy(self.geometry.endpoints, column + 1, row, 1, 0.0088333333333333)
        center = np.asarray(group.get("center"), dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            return None
        error = float(np.linalg.norm(center[:2] - expected))
        if error > 0.003:
            return None
        return {"slot": slot, "center_error_m": error, "measurement_id": evidence["measurement_id"]}

    def act(self, observation, scene):
        control = self.control
        slot = self.candidate_slot()
        evidence = None if slot is None else self.resolved(observation, scene, slot)
        if evidence is not None:
            self.used_batches.add(control.batch_index)
            control._e_source_view_required = False
            self.emit({"event": "resume_small_singleton_with_current_refit", "batch": control.batch_index, **evidence})
        return self.original_act(observation, scene)


class LateSingletonRefitDiagnostic(FrozenIntegratedTransportDiagnostic):
    singleton_refit = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if geometry is not None and len(geometry.control.slots) == 10:
            self.singleton_refit = LateSingletonRefit(geometry, self.emit_neural)

    def restore_singleton_refit(self):
        if self.singleton_refit is not None:
            self.singleton_refit.restore()
            self.singleton_refit = None

    def reset(self, context):
        self.restore_singleton_refit()
        super().reset(context)

    def close(self):
        self.restore_singleton_refit()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(LateSingletonRefitDiagnostic)
