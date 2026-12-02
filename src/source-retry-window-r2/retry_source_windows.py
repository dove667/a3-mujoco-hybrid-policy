"""Retry another public RGB-confirmed window after repeated empty alignment failures."""

import numpy as np
from occupancy_model import confirmed_windows

ALIGNMENT_FAILURE = "local group remains unobserved after distinct near views"
EMPTY_SOURCE_FAILURES = {
    ALIGNMENT_FAILURE,
    "align_observe stopped making pose progress",
}


class SourceRetryWindows:
    def __init__(self, control, probability, emit):
        probability = np.asarray(probability, dtype=float)
        if probability.shape != (80,) or not np.isfinite(probability).all():
            raise ValueError(
                "Require eighty finite initial RGB occupancy probabilities"
            )
        self.control = control
        self.probability = probability.copy()
        self.emit = emit
        self.original = control.perception_request
        self.original_observer = getattr(control, "_source_observation_target", None)
        self.selected = {}
        self.failed_slots = set()
        control.perception_request = self.request
        if self.original_observer is not None:
            control._source_observation_target = self.observation_target

    def restore(self):
        self.control.perception_request = self.original
        if self.original_observer is not None:
            self.control._source_observation_target = self.original_observer

    def observation_target(self, scene):
        group = self.selected.get(self.control.batch_index)
        if group is not None:
            self.control.source_column = group["column"]
        target = self.original_observer(scene)
        basis = getattr(self.control, "_source_observe_basis", {})
        if (
            group is None
            or target is None
            or basis.get("kind") != "public_source_box_and_planned_frontier"
        ):
            return target
        layout = np.asarray(self.control.source_layout)
        previous = basis["planned_indices"]
        delta = layout[group["indices"], :2].mean(0) - layout[previous, :2].mean(0)
        position, rotation = target
        position = np.asarray(position).copy()
        position[:2] += delta
        center = np.asarray(basis["group_center"]).copy()
        center[:2] += delta
        basis.update(
            planned_indices=list(group["indices"]),
            source_column=group["column"],
            source_start_index=group["start"],
            group_center=center.tolist(),
            view_position=position.tolist(),
        )
        return position, rotation

    def maybe_switch(self):
        control = self.control
        if (
            control.stage != "SELECT"
            or control.count != 5
            or control.remaining_steps < 300
            or control._obs is None
            or getattr(control, "_carrying_recovery", False)
        ):
            return
        pads = np.asarray(control._obs["observation.force"])[12:14]
        if len(pads) != 2 or not np.isfinite(pads).all() or max(pads) >= 0.12:
            return
        current = list(control.ledger["planned_indices"])
        batch = control.batch_index
        reports = [r for r in control.batch_reports if r.get("batch_index") == batch]
        if any(r.get("grasp_verified") is True for r in reports):
            return
        matching = [r for r in reports if r.get("indices") == current]
        last = matching[-3:]
        if (
            len(last) != 3
            or len({r.get("attempt") for r in last}) != 3
            or any(r.get("reason") not in EMPTY_SOURCE_FAILURES for r in last)
        ):
            return
        unavailable = set(control.completed_indices) | self.failed_slots | set(current)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                unavailable.update(entry["planned_indices"])
        candidates = confirmed_windows(self.probability, 5, 0.95)
        chosen = None
        for column in (2, 3, 1, 4):
            for group in sorted(
                (g for g in candidates if g["column"] == column),
                key=lambda g: g["start"],
            ):
                if not unavailable.intersection(group["indices"]):
                    chosen = group
                    break
            if chosen is not None:
                break
        if chosen is None:
            return
        self.failed_slots.update(current)
        self.selected[batch] = chosen
        control.ledger["planned_indices"] = list(chosen["indices"])
        # The new source window needs its own visual observation history.
        control._source_memory.pop(batch, None)
        self.emit(
            {
                "event": "retry_alternate_rgb_source_window",
                "controller_step": control.total_steps,
                "batch": batch,
                "previous_indices": current,
                "selected_group": chosen,
                "failed_attempts": [r["attempt"] for r in last],
                "public_pads_n": pads.tolist(),
                "reason": "repeated empty source alignment or observation failures",
                "failure_reasons": [r["reason"] for r in last],
                "input_contract": "Initial public RGB probabilities, public no-contact state, own failed attempts and source reservations",
                "presence_limit": "Initial RGB proposal; normal current vision/grip verification retained",
            }
        )

    def request(self):
        # A switched column belongs to one batch. Without the optional inner
        # packet wrapper, the controller otherwise carries it into later batches.
        batch = self.control.batch_index
        if self.selected and batch not in self.selected:
            indices = self.control.ledger["planned_indices"]
            columns = {int(index) // 20 + 1 for index in indices}
            if len(columns) == 1:
                self.control.source_column = columns.pop()
        value = self.original()
        self.maybe_switch()
        group = self.selected.get(self.control.batch_index)
        if group is None:
            return value
        self.control.source_column = group["column"]
        self.control.ledger["planned_indices"] = list(group["indices"])
        value.update(
            source_column=group["column"],
            source_start_index=group["start"],
            planned_indices=list(group["indices"]),
            requested_indices=list(group["indices"]),
        )
        return value
