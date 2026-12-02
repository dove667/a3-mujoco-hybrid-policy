"""Extend unanchored verified grasps with a reversible public center-only prior."""

import numpy as np
import centered_large_anchor_policy as parent
import large_upright_policy as proposal

from center_prior import predict_center


class PublicCenterAnchor(parent.CenteredSourceAnchor):
    """Keep qualified source anchors and infer only the other packets' centers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.center_only = None

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        if (
            control.stage not in {"TRANSPORT", "PLACE", "INNER_TARGET_VIEW"}
            or self.reference.eef is None
        ):
            return self.original(scene, clearance)
        key = control.batch_index, self.reference.generation
        if key != self.key:
            self.key, self.geometry, self.center_only = key, None, None
        if self.geometry is None and self.center_only is None:
            if self.capture():
                return super().place_pose(scene, clearance)
            if (
                control.count != 5
                or (control.current_report or {}).get("grasp_verified") is not True
            ):
                return self.original(scene, clearance)
            prediction = predict_center(
                self.endpoints, self.reference.eef, control._obs, self.vision.scene
            )
            if prediction is None:
                return self.original(scene, clearance)
            self.center_only = np.asarray(prediction["center_tool"])
            self.emit(
                {
                    "event": "public_geometric_center_for_planning",
                    "batch": control.batch_index,
                    "controller_step": control.total_steps,
                    "reference_generation": self.reference.generation,
                    "grasp_reference_public": self.reference.eef.tolist(),
                    "planning_center_tool": self.center_only.tolist(),
                    "orientation_source": "Live NN; no orientation override",
                    "source_rgb_endpoints": self.endpoints.tolist(),
                    **prediction,
                }
            )
        if self.geometry is not None:
            return super().place_pose(scene, clearance)

        raw_center = control._held_center_local
        control._held_center_local = self.center_only
        try:
            if control.current_report is not None:
                control.current_report.update(
                    planning_held_geometry_source="Public source RGB + grasp EEF center only",
                    planning_held_center_tool=self.center_only.tolist(),
                )
            return self.original(scene, clearance)
        finally:
            control._held_center_local = raw_center


class PublicCenterDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        old = getattr(self, "large_source_anchor", None)
        if old is None or isinstance(old, PublicCenterAnchor):
            return
        old.restore()
        self.large_source_anchor = PublicCenterAnchor(
            old.control,
            old.vision,
            old.reference,
            old.endpoints,
            self.events.append,
        )
        self.large_source_anchor.events = self.events


def make_candidate():
    return proposal.make_policy(PublicCenterDiagnostic)
