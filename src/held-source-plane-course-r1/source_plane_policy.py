"""Plan payload translation from source planes while retaining observed rotation."""

import numpy as np
import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from reference_neural_held_pose import eligible
from source_plane_geometry import source_plane_center


class SourcePlanePlanning(parent.CenteredSourceAnchor):
    def capture(self, scene):
        control = self.control
        rotation = np.asarray(control._selected_rotation)
        if (control.count != 5 or rotation.shape != (3,3)
                or not np.isfinite(rotation).all()
                or abs(rotation[2,2]) < np.cos(np.deg2rad(10))
                or not eligible(control, control._obs, scene,
                                {"stage": control.stage}, self.reference)):
            return False
        estimate = source_plane_center(
            self.endpoints, self.reference.eef, control.geometry.cookie_model_z_m,
        )
        if estimate is None:
            return False
        self.geometry = estimate
        center, metadata = estimate
        self.emit({
            "event": "source_plane_payload_center_for_planning",
            "controller_step": control.total_steps,
            "batch": control.batch_index,
            "reference_generation": self.reference.generation,
            "planning_center_tool": center.tolist(),
            "grasp_reference_public": self.reference.eef.tolist(),
            "planned_source_column": control.source_column,
            **metadata,
        })
        return True

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        if (control.stage not in {"TRANSPORT", "PLACE", "INNER_TARGET_VIEW"}
                or self.reference.eef is None or control._held_center_local is None):
            return self.original(scene, clearance)
        key = control.batch_index, self.reference.generation
        if self.key != key:
            self.key, self.geometry = key, None
        if self.geometry is None and not self.capture(scene):
            return self.original(scene, clearance)
        raw_center = control._held_center_local
        control._held_center_local = self.geometry[0]
        try:
            if control.current_report is not None:
                control.current_report.update(
                    planning_held_geometry_source="RGB source-column plane + public grasp pose + nominal CAD",
                    planning_held_center_tool=self.geometry[0].tolist(),
                    planning_rotation_source="existing held-pose observation",
                )
            return self.original(scene, clearance)
        finally:
            control._held_center_local = raw_center


class SourcePlaneDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    def ensure_anchor(self):
        super().ensure_anchor()
        old = getattr(self, "large_source_anchor", None)
        if old is None or isinstance(old, SourcePlanePlanning):
            return
        old.restore()
        self.large_source_anchor = SourcePlanePlanning(
            old.control, old.vision, old.reference, old.endpoints, self.events.append,
        )
        self.large_source_anchor.events = self.events


def make_candidate():
    return proposal.make_policy(SourcePlaneDiagnostic)
