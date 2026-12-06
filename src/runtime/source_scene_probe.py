"""Observe an unchanged source policy for a labeled, non-scoring 400-action prefix."""

import json
import os
from pathlib import Path

from public_controller_readout import plain_value, policy_controller
import source_xy_policy as xy

GROUP_FIELDS = ("center", "rotation", "confidence", "tilt_deg", "tilt_verified", "width_m",
                "position_error_m", "xy_position_source")
LOCAL_FIELDS = ("state", "valid", "confidence", "reason", "desired_pad_mid_world",
                "correction_world", "relative_error_m", "broad_error_m", "uncertainty_m",
                "gap_width_m", "gap_inner_width_m", "opening_error_m", "recommended_opening",
                "measurement_id", "measurement_step")


def selected(mapping, fields):
    return {key: mapping[key] for key in fields if key in mapping}


class SourceSceneProbe:
    def __init__(self, wrapped, output, limit=400):
        self.wrapped = wrapped
        self.output = Path(output)
        self.limit = limit
        self.count = 0
        self.closed = False
        if self.limit < 1 or self.output.exists():
            raise ValueError("Use a positive diagnostic limit and a fresh output file")

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def reset(self, context):
        if self.count:
            raise ValueError("Diagnostic prefixes use one episode and one artifact directory")
        self.wrapped.reset(context)

    @property
    def finished(self):
        return self.count >= self.limit or self.wrapped.finished

    def act(self, observation, task=""):
        before = policy_controller(self.wrapped) if self.wrapped.started else None
        previous_stage = None if before is None else before.stage
        action = self.wrapped.act(observation, task)
        control = policy_controller(self.wrapped)
        row = {"step": self.count, "previous_stage": previous_stage,
               "scope": "public-derived policy state used by this returned action"}
        if control is not None:
            scene = control._scene or {}
            batch = control.batch_index
            ledger = control.batch_ledger
            row.update(
                returned_stage=control.stage, controller_step=control.total_steps,
                group=selected(scene.get("group") or {}, GROUP_FIELDS),
                local_align=selected(scene.get("local_align") or {}, LOCAL_FIELDS),
                cached_alignment=getattr(control, "_alignment_geometry", None),
                alignment_views=getattr(control, "_alignment_attempt_views", None),
                actual_opening=control.actual_opening, commanded_opening=control.opening,
                selected_center=getattr(control, "_selected_center", None),
                preinsert=getattr(control, "_preinsert", None),
                pick=getattr(control, "_pick", None),
                planned_indices=None if batch >= len(ledger) else ledger[batch]["planned_indices"],
                xy_prior_reason=None if xy.ACTIVE_PRIOR is None else xy.ACTIVE_PRIOR.last_reason,
            )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("a") as stream:
            stream.write(json.dumps(plain_value(row)) + "\n")
        self.count += 1
        return action

    def close(self):
        if not self.closed:
            self.wrapped.events.append({
                "event": "diagnostic_source_scene_prefix",
                "scope": "Prefix only, excluded from task pass-rate estimates",
                "actions": self.count, "limit": self.limit,
            })
            self.closed = True
        self.wrapped.close()


def make_probe():
    output = Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent / "control-scenes.jsonl"
    return SourceSceneProbe(xy.make_candidate(), output)
