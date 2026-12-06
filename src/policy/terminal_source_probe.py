"""Corroborate a final source packet before the native force-guided probe."""

import os

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from terminal_target_channel import TerminalTargetChannel
from upright_grid_runtime import UprightGridReader
from variable_neural_geometry import packet_indices


class TerminalSourceProbe(TerminalTargetChannel):
    def start(self, observation):
        self.source_probe_reader = None
        self.source_probe_observations = []
        self.source_probe_used = False
        super().start(observation)
        geometry = self.variable_geometry_helper
        if self.missing_source_column and geometry is not None:
            self.install_source_probe(geometry)

    def install_source_probe(self, geometry):
        control = geometry.control
        native_request = control._request_alignment_observation

        def request(observation, scene):
            if self.review_source_probe(geometry, observation, scene):
                control.current_report.update(
                    alignment_verified=False, alignment_mode="unknown_force_guided_probe",
                )
                control._advance("DESCEND")
            else:
                native_request(observation, scene)

        control._request_alignment_observation = request
        print("TERMINAL_SOURCE_PROBE_HOOK", flush=True)

    def review_source_probe(self, geometry, observation, scene):
        control = geometry.control
        group = scene.get("group") or {}
        edge = group.get("broad_measurement") or {}
        report = control.current_report or {}
        slots = packet_indices(control)
        pads = np.asarray(observation["observation.force"][12:14], dtype=float)
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        preinsert = getattr(control, "_preinsert", None)
        view_distance = np.inf
        if preinsert is not None:
            view_target = np.asarray(preinsert, dtype=float).copy()
            scope = getattr(self, "high_preinsert_scope", None)
            if scope is not None and scope.installed and scope.control is control:
                view_target[2] += scope.clearance
            view_distance = float(np.linalg.norm(wrist - view_target))
        audit_view = control.batch_index == 3 and report.get("attempt") == 1
        if audit_view:
            print(
                "TERMINAL_SOURCE_PROBE_VIEW",
                {"step": control.total_steps, "stage": control.stage,
                 "view": control._alignment_attempt_views, "slots": slots,
                 "group_indices": group.get("indices"), "batch_sizes": list(control.batch_sizes),
                 "completed": len(control.completed_indices), "edge_rows": edge.get("observed_rows"),
                 "edge_step": edge.get("measurement_step"), "confidence": group.get("confidence"),
                 "edge_confidence": edge.get("confidence"), "edge_uncertainty_m": edge.get("uncertainty_m"),
                 "edge_center": edge.get("center_world"), "edge_observable": edge.get("observable"),
                 "outer_edge_observed": edge.get("outer_edge_observed"),
                 "pads_n": pads.tolist(),
                 "alignment_view_distance_m": view_distance,
                 "local_relative_error_m": report.get("local_relative_error_m"),
                 "local_broad_error_m": report.get("local_broad_error_m"),
                 "source_presence_min": float(np.min(geometry.presence[list(slots)])) if slots else None,
                 "source_reassociation_pending": getattr(control, "_source_reassociation_pending", None) is not None,
                 "holding": bool((scene.get("held") or {}).get("currently_held")),
                 "safety_stop": bool(observation.get("safety_stop")),
                 "reason": report.get("local_alignment_reason"),
                 "retained_views": len(self.source_probe_observations)},
                flush=True,
            )
        if (self.source_probe_used or control.stage != "LOCAL_ALIGN" or control.batch_index != 3
                or list(control.batch_sizes) != [5, 5, 5, 5] or len(control.completed_indices) != 15
                or not slots or tuple(group.get("indices") or ()) != slots
                or set(slots).intersection(control.completed_indices)
                or report.get("local_alignment_reason") != "visible end bands provide a row-axis correction"
                or getattr(control, "_source_reassociation_pending", None) is not None
                or bool((scene.get("held") or {}).get("currently_held")) or observation.get("safety_stop")):
            return False

        center = np.asarray(edge.get("center_world"), dtype=float)
        uncertainty = float(edge.get("uncertainty_m") or np.inf)
        step = edge.get("measurement_step")
        if (center.shape != (3,) or not np.isfinite(np.r_[pads, center, view_distance]).all()
                or max(pads) >= .12 or view_distance > .004
                or not 0.25 <= float(group.get("confidence") or 0.) < .45
                or step not in (control.total_steps, control.total_steps - 1)
                or not edge.get("observable") or not edge.get("outer_edge_observed")
                or edge.get("observed_rows", 0) < 2 or float(edge.get("confidence") or 0.) < .80
                or not 0. <= uncertainty <= .0025
                or abs(float(report.get("local_relative_error_m", np.inf))) > .002
                or abs(float(report.get("local_broad_error_m", np.inf))) > .002
                or np.min(geometry.presence[list(slots)]) < .95):
            return False

        if self.source_probe_reader is None:
            self.source_probe_reader = UprightGridReader(os.environ["A3_SOURCE_UPRIGHT_GRID_WEIGHTS"])
        upright = self.source_probe_reader.read(observation)[list(slots)]
        if audit_view:
            print("TERMINAL_SOURCE_PROBE_UPRIGHT", upright.tolist(), flush=True)
        if not np.isfinite(upright).all() or min(upright) < .995:
            return False

        key = report.get("attempt"), slots
        previous = [item for item in self.source_probe_observations
                    if item[0] == key and 0 < step - item[1] <= 65]
        self.source_probe_observations = previous
        if edge["observed_rows"] >= 4:
            self.source_probe_observations = [*previous[-1:], (key, step, center.copy())]
        if (control._alignment_attempt_views < 2 or len(previous) < 2
                or max(np.linalg.norm(center[:2] - item[2][:2]) for item in previous) > .002):
            return False
        self.source_probe_used = True
        self.emit_neural({
            "event": "corroborate_terminal_source_for_native_probe",
            "batch": control.batch_index, "slots": list(slots), "attempt": key[0],
            "measurement_steps": [*(item[1] for item in previous), step],
            "independent_upright_min": float(min(upright)),
            "native_group_confidence": group["confidence"],
        })
        print("TERMINAL_SOURCE_PROBE_ACCEPTED", flush=True)
        return True


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalSourceProbe)
