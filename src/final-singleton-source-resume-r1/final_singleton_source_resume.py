"""Resume ordinary singleton selection when the current public source fit resolves."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from large_fragment_rim_policy import LargeFragmentRimDiagnostic
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from v10_leaves_17e0363838a9.two5_source1.e_source_view import source_evidence
from v10_leaves_17e0363838a9.two5_source1.legacy.rule_controller import RuleController


class FinalSingletonSourceResume:
    """Consume the existing resolved-source gate in SELECT after a view retry."""

    def __init__(self, geometry, emit):
        self.geometry = geometry
        self.control = geometry.control
        self.emit = emit
        self.attempted = False
        self.original_act = self.control.act
        self.wrapper = self.act
        self.control.act = self.wrapper

    def restore(self):
        if self.control.act is not self.wrapper:
            raise ValueError("Unexpected final singleton action wrapper")
        self.control.act = self.original_act

    def resolved_singleton(self, observation, scene):
        control = self.control
        geometry = self.geometry
        adapter = control.explicit_packet_adapter
        if (
            self.attempted or control.stage != "SELECT" or control.finished
            or control.current_report is not None or control.remaining_steps < 300
            or control.batch_index != len(adapter.operations) - 1
            or control.count != 1 or adapter.initial_count != 0
            or geometry.last_prediction_batch != control.batch_index
            or not control._e_source_view_required or not control._source_view_history
            or control._source_view_active_packet is not None
            or control._source_reassociation_pending is not None
        ):
            return None
        planned, = adapter.operation()["source"]["indices"]
        group = scene.get("group") or {}
        group_indices = group.get("indices")
        held = scene.get("held") or {}
        target = scene.get("target_box") or {}
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            planned in control.completed_indices or group_indices is None
            or tuple(group_indices) != (planned,)
            or held.get("currently_held") is True or target.get("center") is None
            or getattr(control, "_carrying_recovery", False)
            or observation.get("safety_stop", False)
            or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= .12
            or geometry.presence[planned] < geometry.presence_threshold
            or geometry.upright[planned] < geometry.upright_threshold
            or any(control.ledger.get(key) for key in ("held_indices", "taken_indices",
                                                       "extracted_candidate_indices"))
        ):
            return None
        evidence = source_evidence(scene, 1)
        if (not evidence["resolved"] or evidence["measurement_id"] is None
                or evidence["measurement_step"] not in (control.total_steps, control.total_steps + 1)):
            return None
        column, row = divmod(planned, 20)
        if column + 1 in geometry.blocked_columns:
            return None
        expected = grid_group_xy(geometry.endpoints, column + 1, row, 1, .0088333333333333)
        center = np.asarray(group.get("center"), dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            return None
        error = float(np.linalg.norm(center[:2] - expected))
        if error > .003:
            return None
        return {"slot": planned, "center_error_m": error, "measurement_id": evidence["measurement_id"]}

    def act(self, observation, scene):
        decision = self.resolved_singleton(observation, scene)
        if decision is not None:
            self.attempted = True
            self.control._e_source_view_required = False
            self.emit({"event": "resume_final_singleton_selection", **decision})
        return self.original_act(observation, scene)


class FinalSingletonSourceDiagnostic(LargeFragmentRimDiagnostic):
    singleton_resume = None

    def start(self, observation):
        super().start(observation)
        geometry = self.variable_geometry_helper
        if (geometry is not None and isinstance(geometry.control, RuleController)
                and len(geometry.control.slots) == 20):
            self.singleton_resume = FinalSingletonSourceResume(geometry, self.emit_neural)

    def restore_singleton_resume(self):
        if self.singleton_resume is not None:
            self.singleton_resume.restore()
            self.singleton_resume = None

    def reset(self, context):
        self.restore_singleton_resume()
        super().reset(context)

    def close(self):
        self.restore_singleton_resume()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(FinalSingletonSourceDiagnostic)
