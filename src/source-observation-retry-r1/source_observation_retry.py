"""Retry another RGB-supported window after an observation-only source loop."""

from collections import Counter

import numpy as np
from occupancy_model import confirmed_windows


class SourceObservationRetry:
    """Extend an existing source helper using public no-contact observation time."""

    minimum_observation_steps = 180
    maximum_extra_switches_per_batch = 3

    def __init__(self, helper, emit):
        self.helper = helper
        self.control = helper.control
        self.emit = emit
        self.original = helper.maybe_switch
        self.key = None
        self.start_step = None
        self.switch_counts = Counter()
        helper.maybe_switch = self.maybe_switch

    def restore(self):
        self.helper.maybe_switch = self.original

    def reset_age(self):
        self.key = None
        self.start_step = None

    def maybe_switch(self):
        control = self.control
        if control.stage not in {"SELECT", "SOURCE_OBSERVE"}:
            self.original()
            self.reset_age()
            return
        previous = tuple(control.ledger["planned_indices"])
        self.original()
        if tuple(control.ledger["planned_indices"]) != previous:
            self.reset_age()
            return
        if (
            control.stage not in {"SELECT", "SOURCE_OBSERVE"}
            or control.count != 5
            or control.remaining_steps < 300
            or control._obs is None
            or getattr(control, "_carrying_recovery", False)
            or control.ledger.get("state") != "planned"
        ):
            self.reset_age()
            return
        pads = np.asarray(control._obs["observation.force"])[12:14]
        batch = control.batch_index
        if (
            pads.shape != (2,)
            or not np.isfinite(pads).all()
            or np.max(pads) >= 0.12
            or any(
                r.get("batch_index") == batch and r.get("grasp_verified") is True
                for r in control.batch_reports
            )
            or self.switch_counts[batch] >= self.maximum_extra_switches_per_batch
        ):
            self.reset_age()
            return
        key = batch, previous
        step = int(control.total_steps)
        if key != self.key or self.start_step is None or step < self.start_step:
            self.key, self.start_step = key, step
            return
        elapsed = step - self.start_step
        if elapsed < self.minimum_observation_steps or control.stage != "SELECT":
            return
        unavailable = set(control.completed_indices)
        for index, entry in enumerate(control.batch_ledger):
            if index != batch:
                unavailable.update(entry["planned_indices"])
        rejected = self.helper.failed_windows | {previous}
        candidates = confirmed_windows(self.helper.probability, 5, 0.95)
        chosen = None
        for column in (2, 3, 1, 4):
            groups = sorted(
                (g for g in candidates if g["column"] == column),
                key=lambda g: g["start"],
            )
            chosen = next(
                (
                    g
                    for g in groups
                    if tuple(g["indices"]) not in rejected
                    and not unavailable.intersection(g["indices"])
                ),
                None,
            )
            if chosen is not None:
                break
        if chosen is None:
            return
        self.helper.failed_windows.add(previous)
        self.helper.selected[batch] = chosen
        control.ledger["planned_indices"] = list(chosen["indices"])
        control._source_memory.pop(batch, None)
        self.switch_counts[batch] += 1
        self.emit(
            {
                "event": "retry_after_public_source_observation_loop",
                "controller_step": step,
                "batch": batch,
                "previous_indices": list(previous),
                "selected_group": chosen,
                "elapsed_observation_steps": elapsed,
                "minimum_observation_steps": self.minimum_observation_steps,
                "extra_switch_count": self.switch_counts[batch],
                "maximum_extra_switches": self.maximum_extra_switches_per_batch,
                "public_pads_n": pads.tolist(),
                "input_contract": "Initial public RGB occupancy, own unstarted source plan, source reservations and no-contact observation progress",
                "reason": "Observation-only loop without a completed grasp attempt; current vision and grasp verification retained",
            }
        )
        self.reset_age()
