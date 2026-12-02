"""Offer a bounded RGB-model source pose after failed near-field observations."""

import numpy as np
from source_x_bound import grid_group_xy
from v10_leaves_17e0363838a9.two10_inner.rule_controller import (
    PAD_OFFSET,
    opening_from_gap,
)

CONTACT_STAGES = {
    "SELECT",
    "SOURCE_OBSERVE",
    "APPROACH",
    "ALIGN_APPROACH",
    "LOCAL_ALIGN",
    "XY_COARSE",
    "ALIGN_OBSERVE",
    "ALIGN_RETURN",
    "DESCEND",
    "CLOSE",
}


def packet_indices(control):
    ids = tuple(control.ledger["planned_indices"])
    if (
        len(ids) != 5
        or any(not isinstance(i, (int, np.integer)) for i in ids)
        or ids[0] < 0
        or ids[-1] >= 80
        or ids != tuple(range(ids[0], ids[0] + 5))
        or ids[0] // 20 != ids[-1] // 20
    ):
        return None
    return ids


class NeuralSourceGeometry:
    max_steps = 80
    presence_threshold = 0.95
    upright_threshold = 0.98

    def __init__(self, control, endpoints, presence, upright, emit):
        self.control = control
        self.endpoints = np.asarray(endpoints, dtype=float).copy()
        self.presence = np.asarray(presence, dtype=float).copy()
        self.upright = np.asarray(upright, dtype=float).copy()
        if (
            self.endpoints.shape != (4,)
            or not np.isfinite(self.endpoints).all()
            or any(
                p.shape != (80,)
                or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))
                for p in (self.presence, self.upright)
            )
        ):
            raise ValueError("Require finite RGB grid and two80-position probabilities")
        self.emit = emit
        self.blocked_columns = set()
        self.used_columns = set()
        self.active = None
        self.original_act = control.act
        self.original_local = control._local_align

        def act(observation, scene):
            pads = np.asarray(observation["observation.force"])[12:14]
            if control.stage in CONTACT_STAGES and control.count == 5:
                ids = packet_indices(control)
                if ids and (not np.isfinite(pads).all() or max(pads) >= 0.4):
                    self.blocked_columns.add(ids[0] // 20 + 1)
            return self.original_act(observation, scene)

        self.installed_act = act
        self.installed_local = self.local_align
        control.act = act
        control._local_align = self.installed_local

    def restore(self):
        if self.control.act is not self.installed_act:
            raise ValueError("Unexpected source-controller action wrapper")
        if self.control._local_align is not self.installed_local:
            raise ValueError("Unexpected source alignment wrapper")
        self.control.act = self.original_act
        self.control._local_align = self.original_local

    def eligible(self, observation, scene):
        c = self.control
        if (
            c.stage != "LOCAL_ALIGN"
            or c.count != 5
            or c.remaining_steps < 300
            or c._alignment_attempt_views < 2
            or c.current_report is None
            or getattr(c, "_carrying_recovery", False)
            or float((scene.get("group") or {}).get("confidence", 0)) >= 0.45
            or (
                (scene.get("local_align") or {}).get("valid")
                and float(scene["local_align"].get("confidence", 0)) >= 0.6
            )
            or any(
                c.ledger.get(key)
                for key in (
                    "held_indices",
                    "taken_indices",
                    "extracted_candidate_indices",
                )
            )
            or any(
                r.get("batch_index") == c.batch_index
                and r.get("grasp_verified") is True
                for r in c.batch_reports
            )
        ):
            return None
        ids = packet_indices(c)
        if ids is None or set(ids).intersection(c.completed_indices):
            return None
        column = ids[0] // 20 + 1
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            column in self.blocked_columns
            or column in self.used_columns
            or pads.shape != (2,)
            or not np.isfinite(pads).all()
            or max(pads) >= 0.12
            or min(self.presence[list(ids)]) < self.presence_threshold
            or min(self.upright[list(ids)]) < self.upright_threshold
        ):
            return None
        xy = grid_group_xy(self.endpoints, column, ids[0] % 20, 5, 0.0088333333333333)
        previous = np.asarray(c._selected_center, dtype=float)
        if (
            not np.isfinite(xy).all()
            or previous.shape != (3,)
            or not np.isfinite(previous).all()
            or np.linalg.norm(xy - previous[:2]) > 0.03
        ):
            return None
        return ids, column, xy

    def begin(self, observation, ids, column, xy):
        c = self.control
        cross = self.endpoints[2:] - self.endpoints[:2]
        yaw = np.arctan2(cross[1], cross[0])
        co, si = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]])
        height = float(c.geometry.cookie_model_z_m)
        center = np.r_[xy, height]
        c.source_column = column
        c._apply_group_geometry(
            {
                "center": center,
                "rotation": rotation,
                "tilt_deg": 0.0,
                "tilt_verified": False,
            }
        )
        c._pick_rotation = rotation @ c._pick_rotation
        c._pick = center + [0, 0, 0.01] - c._pick_rotation @ PAD_OFFSET
        c._high = c._pick + [0, 0, c._clearance]
        c._preinsert = c._pick + [0, 0, 0.024]
        c._trial = c._pick + [0, 0, 0.012]
        c._held_cookie_local = c._pick_rotation.T @ rotation
        c._group_offset = PAD_OFFSET - c._pick_rotation.T @ np.array([0, 0, 0.01])
        span = 4 * 0.0088333333333333 + 2 * c.half_size[1]
        c.opening = c._initial_opening = opening_from_gap(span + 0.0015)
        c.current_report.update(
            alignment_verified=False,
            alignment_mode="public_neural_pose_then_measured_force_width_trial",
            neural_source_center=center.tolist(),
        )
        pose, current_rotation = c._snapshot_pose(observation)
        high_z = max(float(pose[2]), float(c._high[2]))
        self.active = {
            "ids": ids,
            "batch": c.batch_index,
            "start": c.total_steps,
            "phase": 0,
            "targets": [
                (np.r_[pose[:2], high_z], current_rotation.copy(), 0.0035),
                (np.r_[c._high[:2], high_z], c._pick_rotation.copy(), 0.006),
                (c._preinsert.copy(), c._pick_rotation.copy(), 0.0012),
            ],
        }
        self.used_columns.add(column)
        self.emit(
            {
                "event": "begin_public_neural_source_geometry",
                "controller_step": c.total_steps,
                "batch": c.batch_index,
                "indices": list(ids),
                "column": column,
                "center": center.tolist(),
                "yaw": float(yaw),
                "initial_presence_min": float(min(self.presence[list(ids)])),
                "initial_upright_min": float(min(self.upright[list(ids)])),
                "near_views": c._alignment_attempt_views,
                "max_control_steps": self.max_steps,
                "visual_alignment_verified": False,
                "input_contract": "Initial public RGB models, nominal CAD, own source history and current no-contact proprioception",
            }
        )

    def abort(self, reason):
        c = self.control
        self.emit(
            {
                "event": "abort_public_neural_source_geometry",
                "controller_step": c.total_steps,
                "reason": reason,
            }
        )
        self.active = None
        c._start_source_recovery(reason, carrying=False)
        return c._hold()

    def local_align(self, observation, scene):
        c = self.control
        if self.active is None:
            chosen = self.eligible(observation, scene)
            if chosen is None:
                return self.original_local(observation, scene)
            self.begin(observation, *chosen)
        active = self.active
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            c.total_steps - active["start"] > self.max_steps
            or packet_indices(c) != active["ids"]
            or c.batch_index != active["batch"]
        ):
            return self.abort("neural source pose budget or own-plan changed")
        if not np.isfinite(pads).all() or max(pads) >= 0.12:
            return self.abort("neural source pose preinsert contact")
        target, rotation, speed = active["targets"][active["phase"]]
        action, reached = c._servo(observation, target, rotation, speed, 0.001)
        if reached:
            active["phase"] += 1
            c._metric = None
            if active["phase"] == 3:
                self.emit(
                    {
                        "event": "handoff_neural_source_geometry_to_native_descend",
                        "controller_step": c.total_steps,
                        "batch": c.batch_index,
                        "indices": list(active["ids"]),
                        "alignment_verified": False,
                        "native_grasp_verification": "Original bilateral force, width, trial lift and current visual count",
                    }
                )
                self.active = None
                c._advance("DESCEND")
        return action
