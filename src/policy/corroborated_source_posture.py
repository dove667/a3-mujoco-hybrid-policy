"""Recheck a tilted entry pose against the retained grid and near source images."""

import numpy as np

from source_x_bound import grid_group_xy
from variable_neural_geometry import packet_indices


class CorroboratedSourcePosture:
    """Replace the first deep grasp pose when two public fits agree on an upright packet."""

    def start(self, observation):
        self.upright_entry_evidence = None
        self.upright_entry_revised = False
        super().start(observation)

    def act(self, observation, task=""):
        geometry = self.variable_geometry_helper
        if geometry is not None and not self.upright_entry_revised:
            self.review_upright_entry(geometry, observation)
        return super().act(observation, task)

    def review_upright_entry(self, geometry, observation):
        control = geometry.control
        adapter = control.explicit_packet_adapter
        if (
            len(control.slots) != 20 or list(control.batch_sizes) != [5, 5, 5, 5]
            or adapter.initial_count or control.batch_index != 0 or control.stage != "LOCAL_ALIGN"
            or geometry.active is not None or observation.get("safety_stop")
        ):
            return
        report = control.current_report or {}
        slots = packet_indices(control)
        if not slots or report.get("attempt") != 1 or len(slots) != 5 or slots[0] % 20 < 7:
            return
        column, start = divmod(slots[0], 20)
        leading = slice(column * 20, column * 20 + 4)
        posture = geometry.upright[list(slots)]
        if (
            max(geometry.presence[leading]) > .05 or min(geometry.presence[list(slots)]) < .95
            or min(posture[1:]) < .98 or posture[0] < .20
            or abs(float(control._selected_rotation[2, 2])) > np.cos(.22)
        ):
            return
        pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
        wrist = np.asarray(observation["observation.eef_pose"][:3], dtype=float)
        high = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .018
        if not np.isfinite(np.r_[pads, wrist]).all() or max(pads) >= .12 or wrist[2] < high:
            return

        scene = control._scene or {}
        group = scene.get("group") or {}
        alignment = scene.get("local_align") or {}
        associated = group.get("source_row_association") or {}
        measurement = group.get("measurement_id")
        step = group.get("measurement_step")
        if (
            not measurement or step not in (control.total_steps, control.total_steps - 1)
            or tuple(group.get("indices") or ()) != slots
            or group.get("tilt_verified") or float(group.get("confidence") or 0.) < .52
            or associated.get("state") != "associated" or associated.get("measurement_step") != step
            or associated.get("overlapping_selected_rows") != list(range(5))
            or float(associated.get("upright_score") or 0.)
            < float(associated.get("candidate_score") or 0.) + .10
            or not .018 <= abs(float(alignment.get("broad_error_m") or 0.)) <= .045
        ):
            return
        center = np.asarray(group.get("center"), dtype=float)
        initial_xy = grid_group_xy(geometry.endpoints, column + 1, start, 5, .0088333333333333)
        if (center.shape != (3,) or not np.isfinite(center).all()
                or np.linalg.norm(center[:2] - initial_xy) > .006):
            return
        previous = self.upright_entry_evidence
        if previous is None or previous[0] != slots or step - previous[1] > 30:
            self.upright_entry_evidence = slots, step, measurement, center.copy()
            return
        if (step - previous[1] < 4 or measurement == previous[2]
                or np.linalg.norm(center - previous[3]) > .0025):
            return

        axis = np.asarray(geometry.endpoints, dtype=float).reshape(2, 2)
        axis = (axis[1] - axis[0]) / np.linalg.norm(axis[1] - axis[0])
        x, y = axis
        rotation = np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]])
        entry_center = np.r_[initial_xy, (center[2] + previous[3][2]) / 2]
        control._apply_group_geometry({"center": entry_center, "rotation": rotation})
        control._alignment_geometry = None
        control._last_alignment_measurement = None
        control._near_coarse_done = False
        control._advance("APPROACH")
        self.upright_entry_revised = True
        self.emit_neural({
            "event": "correct_tilted_initial_source_from_near_upright_views",
            "batch": control.batch_index, "slots": list(slots), "center_m": entry_center.tolist(),
            "near_measurements": [previous[2], measurement],
        })
