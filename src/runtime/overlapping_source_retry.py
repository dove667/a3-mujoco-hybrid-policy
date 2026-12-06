"""Retry a different complete window without discarding its still-present neighbors."""

import numpy as np
from occupancy_model import confirmed_windows
from retry_source_windows import EMPTY_SOURCE_FAILURES, SourceRetryWindows


class OverlappingSourceRetryWindows(SourceRetryWindows):
    minimum_failed_attempts = 3

    def __init__(self, control, probability, emit):
        super().__init__(control, probability, emit)
        self.failed_windows = set()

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
        last = matching[-self.minimum_failed_attempts:]
        if (
            len(last) != self.minimum_failed_attempts
            or len({r.get("attempt") for r in last}) != self.minimum_failed_attempts
            or any(r.get("reason") not in EMPTY_SOURCE_FAILURES for r in last)
        ):
            return
        # An empty visual failure rejects this tuple, not every cookie in it.
        # Completed source positions and other batches remain unavailable.
        unavailable = set(control.completed_indices)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                unavailable.update(entry["planned_indices"])
        rejected = self.failed_windows | {tuple(current)}
        candidates = confirmed_windows(self.probability, 5, 0.95)
        chosen = None
        for column in (2, 3, 1, 4):
            for group in sorted(
                (g for g in candidates if g["column"] == column),
                key=lambda g: g["start"],
            ):
                if (
                    tuple(group["indices"]) not in rejected
                    and not unavailable.intersection(group["indices"])
                ):
                    chosen = group
                    break
            if chosen is not None:
                break
        if chosen is None:
            return
        self.failed_windows.add(tuple(current))
        self.selected[batch] = chosen
        control.ledger["planned_indices"] = list(chosen["indices"])
        control._source_memory.pop(batch, None)
        self.emit({
            "event": "retry_alternate_rgb_source_window",
            "controller_step": control.total_steps,
            "batch": batch,
            "previous_indices": current,
            "selected_group": chosen,
            "failed_attempts": [r["attempt"] for r in last],
            "minimum_failed_attempts": self.minimum_failed_attempts,
            "public_pads_n": pads.tolist(),
            "overlap_with_failed_window": len(set(current).intersection(chosen["indices"])),
            "failed_windows": [list(w) for w in sorted(self.failed_windows)],
            "failure_reasons": [r["reason"] for r in last],
            "reason": "Repeated empty visual failures; choose another confirmed tuple, including overlapping neighbors",
            "input_contract": "Initial public RGB probabilities, public no-contact state, own failed attempts and source reservations",
            "presence_limit": "Initial RGB proposal; current vision and independent grasp verification retained",
        })
