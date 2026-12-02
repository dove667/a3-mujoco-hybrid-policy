"""Preserve a supported upright payload through a large-box placement."""

import os

import numpy as np
import torch

from conditional_posture_reader import ConditionalPostureReader
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from registered_posture_policy import RegisteredPostureDiagnostic
from registered_posture_policy import make_candidate as make_control
from source_plane_geometry import source_plane_center


UP = np.array([0.0, 0.0, 1.0])
MAXIMUM_NOMINAL_TILT_DEG = 20.0
SEATING_HEIGHT_MARGIN_M = 0.004


def yaw_rotation(yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


def upright_goal(lift_rotation, original_goal):
    """Keep the lift attitude and select the closest heading about world Z."""
    proposed_normal = original_goal @ lift_rotation.T @ UP
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(proposed_normal[2], -1.0, 1.0))))
    if tilt_deg < MAXIMUM_NOMINAL_TILT_DEG:
        return None
    relative = original_goal @ lift_rotation.T
    yaw = np.arctan2(relative[1, 0] - relative[0, 1], relative[0, 0] + relative[1, 1])
    return yaw_rotation(yaw) @ lift_rotation, tilt_deg


class UprightPlacement:
    def __init__(self, control, endpoints, reader, initial_scores, presence, emit):
        self.control, self.endpoints, self.reader = control, endpoints, reader
        self.initial_scores, self.presence, self.emit = initial_scores, presence, emit
        self.key = None
        self.reset_attempt()
        self.original = control._place_pose
        self.bound = self.place_pose
        control._place_pose = self.bound

    def reset_attempt(self):
        self.approach_score = None
        self.approach_reads = 0
        self.samples = []
        self.center_tool = None
        self.armed_rotation = None

    def restore(self):
        if self.control._place_pose == self.bound:
            self.control._place_pose = self.original

    @torch.inference_mode()
    def first_approach_score(self, rgb, ids):
        patches, valid, _ = self.reader.sampler.sample(rgb, self.endpoints)
        if min(valid[list(ids)]) < 0.95:
            return None
        selected = np.ascontiguousarray(patches[list(ids)])
        pixels = torch.from_numpy(selected).permute(0, 3, 1, 2).contiguous().float() / 255
        scores = self.reader.model(pixels).sigmoid().numpy()
        return float(scores.min()) if np.isfinite(scores).all() else None

    def observe(self, observation):
        control = self.control
        report = control.current_report
        if report is None:
            self.key = None
            self.reset_attempt()
            return
        ids = tuple(control.ledger.get("planned_indices") or ())
        key = control.batch_index, report.get("attempt"), ids
        if key != self.key:
            self.key = key
            self.reset_attempt()
        if (control.count != 5 or len(ids) != 5 or not all(0 <= slot < 80 for slot in ids)
                or ids != tuple(range(ids[0], ids[0] + 5)) or ids[0] // 20 != ids[-1] // 20
                or min(self.presence[list(ids)]) < 0.99 or min(self.initial_scores[list(ids)]) < 0.99):
            return
        pose = np.asarray(observation["observation.eef_pose"][:7])
        pads = np.asarray(observation["observation.force"][12:14])
        if not np.isfinite(pose).all() or not np.isfinite(pads).all():
            return
        if (control.stage == "APPROACH" and self.approach_reads < 5
                and (self.approach_score is None or self.approach_score < 0.98)):
            source_top = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m
            if pose[2] >= source_top + 0.035 and max(pads) < 0.12:
                self.approach_reads += 1
                score = self.first_approach_score(observation["observation.images.front"], ids)
                if score is not None:
                    self.approach_score = max(score, self.approach_score or 0.0)
                if self.approach_score is not None and self.approach_score >= 0.98:
                    self.emit({
                        "event": "confirm_upright_source_before_placement",
                        "batch": control.batch_index, "source_indices": list(ids),
                        "minimum_upright": self.approach_score,
                        "controller_step": control.total_steps,
                    })
        if self.approach_score is None or self.approach_score < 0.98 or control.stage != "CLOSE":
            return
        if self.center_tool is not None:
            return
        if not (0.25 <= min(pads) <= max(pads) <= 2.2):
            self.samples.clear()
            return
        proposed = source_plane_center(self.endpoints, pose, control.geometry.cookie_model_z_m)
        if proposed is None or proposed[1]["source_column_inferred"] != ids[0] // 20 + 1:
            self.samples.clear()
            return
        self.samples.append(proposed[0])
        if len(self.samples) >= 3:
            observed = np.asarray(self.samples[-3:])
            median = np.median(observed, axis=0)
            if np.linalg.norm(observed - median, axis=1).max() <= 0.001:
                self.center_tool = median

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        position, rotation = self.original(scene, clearance)
        report = control.current_report or {}
        if (self.center_tool is None or control.stage not in {"TRANSPORT", "PLACE"}
                or control._repairing or not bool(report.get("grasp_verified"))
                or not bool(report.get("count_verified"))
                or control._carry_source_high_pose is None):
            return position, rotation
        box = control._target_box_reference
        if not box or not box.get("anchor_confirmed") or float(box.get("confidence", 0)) < 0.80:
            return position, rotation
        box_rotation = yaw_rotation(float(box["yaw"]))
        if self.armed_rotation is None:
            _, lift_rotation = control._carry_source_high_pose
            candidate = upright_goal(lift_rotation, rotation)
            if candidate is None:
                return position, rotation
            target_rotation, tilt_deg = candidate
            self.armed_rotation = box_rotation.T @ target_rotation
            self.emit({
                "event": "preserve_upright_payload_at_large_target",
                "batch": control.batch_index,
                "source_indices": list(self.key[2]),
                "predicted_nominal_tilt_deg": tilt_deg,
                "approach_minimum_upright": self.approach_score,
                "public_grasp_center_tool_m": self.center_tool.tolist(),
                "seating_height_margin_m": SEATING_HEIGHT_MARGIN_M,
                "controller_step": control.total_steps,
            })
        target_rotation = box_rotation @ self.armed_rotation
        local = np.asarray(control._expected_local_center) + [0, 0, clearance + SEATING_HEIGHT_MARGIN_M]
        payload_center = np.asarray(box["center"]) + box_rotation @ local
        return payload_center - target_rotation @ self.center_tool, target_rotation


class UprightPlacementDiagnostic(RegisteredPostureDiagnostic):
    upright_placement = None
    upright_inputs = None

    def restore_upright_placement(self):
        if self.upright_placement is not None:
            self.upright_placement.restore()
            self.upright_placement = None

    def reset(self, context):
        self.restore_upright_placement()
        self.upright_inputs = None
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if self.variable_branch or self.events[0]["capacity"] != 20:
            return
        source = next((event for event in self.events
                       if event.get("event") == "initial_public_neural_source_geometry"), None)
        if source is None:
            return
        reader = ConditionalPostureReader(os.environ["A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS"],
                                          os.environ["A3_SOURCE_GRID_WEIGHTS"])
        scores = reader.read(observation)
        if not np.allclose(source["endpoints"], reader.last_endpoints, atol=1e-6, rtol=0):
            return
        self.upright_inputs = (reader.last_endpoints, reader, scores, np.asarray(source["presence"]))

    def act(self, observation, task=""):
        if self.upright_inputs is not None:
            control = policy_controller(self)
            if control is not None and len(control.slots) == 20:
                if self.upright_placement is None or self.upright_placement.control is not control:
                    self.restore_upright_placement()
                    self.upright_placement = UprightPlacement(control, *self.upright_inputs, self.emit_neural)
                self.upright_placement.observe(observation)
        return super().act(observation, task)

    def close(self):
        self.restore_upright_placement()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(UprightPlacementDiagnostic)
