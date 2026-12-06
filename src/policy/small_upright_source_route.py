"""Plan two verified upright source packets before moving a small-box gripper."""

from itertools import combinations

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from large_box_wall_clearance import InitialTargetYawClearance
from multitarget_policy import configured
from occupancy_model import confirmed_windows


def upright_source_pair(presence, upright, original):
    if (presence.shape != (80,) or upright.shape != (80,)
            or not np.isfinite(presence).all() or not np.isfinite(upright).all()
            or np.count_nonzero(presence >= .95) < 72):
        return None
    candidates = []
    for group in confirmed_windows(presence, 5, .99):
        if group["column"] != original[0] // 20 + 1 and min(upright[group["indices"]]) >= .95:
            candidates.append(group)
    candidates.sort(key=lambda group: (group["column"], group["start"]))
    pairs = [
        (first, second) for first, second in combinations(candidates, 2)
        if first["column"] == second["column"] and second["start"] - first["start"] >= 5
    ]
    if not pairs:
        return None
    return max(pairs, key=lambda pair: (
        min(float(upright[slot]) for group in pair for slot in group["indices"]),
        pair[1]["start"] - pair[0]["start"],
    ))


class SmallUprightSourceRoute(InitialTargetYawClearance):
    selection_control = None
    native_select = None
    next_pair = None
    upright_route_applied = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.native_select is not None or self.observation_retry is None:
            return
        control = self.observation_retry.control
        if (control.batch_index != 0 or len(control.slots) != 10
                or list(control.batch_sizes) != [5, 5]
                or getattr(control, "explicit_packet_adapter", None) is not None):
            return
        original = control.ledger["planned_indices"]
        if len(original) != 5:
            return
        presence = self.initial_probabilities("initial_rgb_source_occupancy")
        upright = self.initial_probabilities("initial_rgb_upright_grid")
        self.next_pair = upright_source_pair(presence, upright, original)
        self.selection_control = control
        self.native_select = control._select
        if self.next_pair is not None:
            control._select = self.select_public_source

    def initial_probabilities(self, event):
        values = next((row["probability"] for row in self.events if row.get("event") == event), None)
        return np.asarray(values, dtype=float)

    def select_public_source(self, scene):
        control = self.selection_control
        group = scene.get("group") or {}
        indices = group.get("indices")
        pads = np.asarray(control._obs["observation.force"], dtype=float)[12:14]
        plan = control.ledger["planned_indices"]
        if (control.batch_index != 0 or control.ledger.get("attempts") != 0
                or not group.get("tilt_verified") or float(group.get("confidence") or 0.) < .75
                or not 35. <= float(group.get("tilt_deg") or 0.) <= 65.
                or indices is None or tuple(indices) != tuple(plan)
                or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= .12
                or any(entry["state"] != "planned" or entry["attempts"] for entry in control.batch_ledger)):
            return self.native_select(scene)
        self.apply_upright_source_pair(plan, float(group["tilt_deg"]))
        return False

    def apply_upright_source_pair(self, original, tilt):
        control = self.selection_control
        helper = self.observation_retry.helper
        for batch, replacement in enumerate(self.next_pair):
            helper.selected[batch] = replacement
            control.batch_ledger[batch]["planned_indices"] = list(replacement["indices"])
            control._source_memory.pop(batch, None)
        self.upright_route_applied = True
        self.emit_neural({
            "event": "choose_public_upright_small_source_pair",
            "previous_first_indices": list(original),
            "previous_first_tilt_deg": tilt,
            "new_indices": [list(packet["indices"]) for packet in self.next_pair],
        })
        control._select = self.native_select

    def restore_selector(self):
        if self.native_select is not None:
            self.selection_control._select = self.native_select
            self.selection_control = self.native_select = self.next_pair = None

    def reset(self, context):
        self.restore_selector()
        self.upright_route_applied = False
        super().reset(context)

    def close(self):
        self.restore_selector()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallUprightSourceRoute)
