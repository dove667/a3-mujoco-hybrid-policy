"""Keep the original source path until early finger contact calls for a retreat."""

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from small_upright_source_return import SmallUprightSourceReturn


class SmallContactUprightRoute(SmallUprightSourceReturn):
    contact_retreat = None

    def act(self, observation, task=""):
        if self.next_pair is not None and not self.upright_route_applied and self.contact_retreat is None:
            self.review_source_contact(observation)
        return super().act(observation, task)

    def review_source_contact(self, observation):
        control = self.selection_control
        if (control.batch_index != 0 or control.stage not in ("ALIGN_APPROACH", "LOCAL_ALIGN")
                or control._safe_source_high is None or control._repairing):
            return
        report = control.current_report or {}
        tilt = float(report.get("tilt_deg") or 0.)
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        if (report.get("attempt") != 1 or not control._selected_tilt_verified
                or not 35. <= tilt <= 65. or not float(report.get("group_confidence") or 0.) >= .75
                or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) < 2.):
            return
        self.contact_retreat = tuple(control.ledger["planned_indices"]), tilt
        self.emit_neural({
            "event": "retreat_after_early_tilted_source_contact",
            "previous_first_indices": list(self.contact_retreat[0]),
            "stage": control.stage,
            "pads_n": pads.tolist(),
        })
        control._retry("early tilted-source contact before grasp descent", observation)

    def select_public_source(self, scene):
        control = self.selection_control
        if self.contact_retreat is None or control.batch_index != 0:
            return self.native_select(scene)
        original, tilt = self.contact_retreat
        current = tuple(control.ledger["planned_indices"])
        pads = np.asarray(control._obs["observation.force"], dtype=float)[12:14]
        if (current != original or control.ledger["state"] != "recovery_needed"
                or getattr(control, "_carrying_recovery", False)
                or any(control.ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))
                or pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= .12):
            return self.native_select(scene)
        control.ledger.update(state="planned", recovery_indices=[])
        self.apply_upright_source_pair(original, tilt)
        return False

    def reset(self, context):
        self.contact_retreat = None
        super().reset(context)


def make_candidate():
    install_base_geometry_hook()
    return configured(SmallContactUprightRoute)
