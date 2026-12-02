"""Change source-plane translation while retaining the qualified parent rotation."""

import numpy as np

import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from source_plane_geometry import source_plane_center


class MatchedPlaneAnchor(parent.CenteredSourceAnchor):
    def capture(self):
        if not super().capture():
            return False
        old_center, old_rotation = self.geometry
        estimate = source_plane_center(
            self.endpoints, self.reference.eef,
            self.control.geometry.cookie_model_z_m,
        )
        if estimate is None:
            self.emit({
                "event": "matched_plane_rejected_keep_parent_geometry",
                "batch": self.control.batch_index,
            })
            return True
        center, metadata = estimate
        self.geometry = center, old_rotation
        self.emit({
            "event": "matched_source_plane_translation",
            "controller_step": self.control.total_steps,
            "batch": self.control.batch_index,
            "old_center_tool": np.asarray(old_center).tolist(),
            "new_center_tool": center.tolist(),
            "rotation_source": "unchanged qualified RGB source/grasp anchor",
            **metadata,
        })
        return True


class MatchedPlaneDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        old = getattr(self, "large_source_anchor", None)
        if old is None or isinstance(old, MatchedPlaneAnchor):
            return
        old.restore()
        self.large_source_anchor = MatchedPlaneAnchor(
            old.control, old.vision, old.reference, old.endpoints, self.events.append,
        )
        self.large_source_anchor.events = self.events


def make_candidate():
    return proposal.make_policy(MatchedPlaneDiagnostic)
