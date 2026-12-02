"""Route a visually verified half-filled small box to the existing empty-column controller."""

import os
from dataclasses import replace

import torch
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import centered_large_anchor_policy as frozen
import large_upright_policy as factory
from evaluate_prefilled_row_anchor import AnchoredPrefilledPlacement
from prefill_context_runtime import PrefillContextReader
from recorded_handoff_search import RecordedHandoffSearch


class KnownOccupiedPrefilled(AnchoredPrefilledPlacement):
    def __init__(self, config, occupied_column):
        if occupied_column not in (1, 2):
            raise ValueError("Require a visually selected occupied column")
        super().__init__(config, weights=None)
        self.visual_occupied_column = occupied_column

    def occupied_column(self, observation):
        self.selection["target_selected_by"] = "frozen_public_context_rgb"
        return self.visual_occupied_column


class PrefilledInner:
    """Expose the selected controller through the existing public readout contract."""

    def __init__(self, transfer):
        self.transfer = transfer

    @property
    def policy(self):
        return self.transfer.transfer.policy.active

    @property
    def finished(self):
        return self.transfer.finished

    def act(self, observation, task=""):
        return self.transfer.act(observation, task)

    def close(self):
        self.transfer.close()


class VisualPrefilledDiagnostic(frozen.ReplanGatedCenteredDiagnostic):
    def __init__(self, *args, **kwargs):
        self.prefilled = None
        self.prefill_checked = False
        self.prefill_reader = None
        super().__init__(*args, **kwargs)

    def reset(self, context):
        super().reset(context)
        self.prefilled = None
        self.prefill_checked = False

    @property
    def trace(self):
        if self.prefilled is None:
            return super().trace
        return self.events + list(self.executed_actions) + [{
            "event": "public_prefilled_selection",
            "selection": self.prefilled.selection,
        }]

    def select_prefilled(self, observation):
        if self.prefill_reader is None:
            self.prefill_reader = PrefillContextReader(os.environ["A3_PREFILL_CONTEXT_WEIGHTS"])
        capacity, _ = self.choose_capacity(observation)
        selection = self.prefill_reader.read(observation, capacity)
        event = {"event": "initial_public_prefill_context", **selection, "installed": False}
        occupied = selection["occupied_column"]
        if occupied is None:
            return event

        # Install the frozen initial source geometry before initializing the existing handler.
        super().start(observation)
        transfer = KnownOccupiedPrefilled(
            load_config(resource_root() / "configs/cookie_batch.yaml"), occupied,
        )
        with torch.random.fork_rng(devices=[]):
            transfer.reset(replace(self.context, task="Fill the visually observed empty target column."))
        if not transfer.initialize_transfer(observation):
            event["reason"] = "No public verified five-cookie source group"
            transfer.close()
            return event
        self.inner.close()
        self.inner = PrefilledInner(transfer)
        self.prefilled = transfer
        self.internal_plan = "Fill the visually observed empty target column."
        event["installed"] = True
        return event

    def act(self, observation, task=""):
        pending = None
        if not self.prefill_checked:
            self.prefill_checked = True
            pending = self.select_prefilled(observation)
        if self.prefilled is None:
            result = super().act(observation, task)
        else:
            # Keep the existing public-frame, action, reference and contact diagnostics.
            # Source-window overlays apply to the normal two-packet route only.
            self.last_public_images = {
                camera: observation[f"observation.images.{camera}"].copy()
                for camera in ("front", "left_wrist", "right_wrist")
            }
            result = RecordedHandoffSearch.act(self, observation, task)
        if pending is not None:
            self.events.append(pending)
        return result


def make_candidate():
    return factory.make_policy(VisualPrefilledDiagnostic)
