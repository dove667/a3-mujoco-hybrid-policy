"""Constrain the held packet's closing-axis center using verified bilateral grip."""

import numpy as np
import large_source_anchor_policy as parent
import large_upright_policy as proposal
from v10_leaves_17e0363838a9.two10_inner.rule_controller import PAD_OFFSET


def center_on_gripper_midplane(center):
    value = np.asarray(center, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Require a finite three-dimensional tool-frame packet center")
    result = value.copy()
    result[0] = PAD_OFFSET[0]
    return result


class CenteredSourceAnchor(parent.QualifiedSourceAnchor):
    def capture(self):
        if not super().capture():
            return False
        raw_center, rotation = self.geometry
        center = center_on_gripper_midplane(raw_center)
        self.geometry = center, rotation
        self.emit({
            "event": "center_verified_packet_on_gripper_midplane",
            "batch": self.control.batch_index,
            "source_proposal_center_tool": raw_center.tolist(),
            "planning_center_tool": center.tolist(),
            "constraint": "Symmetric jaw closing axis X, verified count5 and stable bilateral force/width",
        })
        return True


class CenteredLargeDiagnostic(parent.LargeAnchoredDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        old = getattr(self, "large_source_anchor", None)
        if old is None or isinstance(old, CenteredSourceAnchor):
            return
        old.restore()
        self.large_source_anchor = CenteredSourceAnchor(
            old.control, old.vision, old.reference, old.endpoints, self.events.append,
        )
        self.large_source_anchor.events = self.events


class ReplanGatedCenteredDiagnostic(CenteredLargeDiagnostic):
    def start(self, observation):
        super().start(observation)
        if self.events[0]["capacity"] != 20:
            return
        replanned = any(
            event.get("event") == "initial_rgb_large_source_replan"
            and event.get("installed") is True
            for event in self.events
        )
        if not replanned:
            proposal.ACTIVE_LARGE = None
        self.events.append({
            "event": "scope_large_upright_to_rgb_replanned_source",
            "enabled": replanned,
            "basis": "Public RGB contradicted the original source packet plan",
        })


def make_centered():
    return proposal.make_policy(CenteredLargeDiagnostic)


def make_replan_gated():
    return proposal.make_policy(ReplanGatedCenteredDiagnostic)
