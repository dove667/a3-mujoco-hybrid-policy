"""Keep source reobservation centered on the currently requested RGB window."""

import numpy as np


def install_requested_source_view(control, emit):
    original = control._source_observation_target
    logged = set()

    def observe(scene):
        request = control.perception_request()
        result = original(scene)
        basis = getattr(control, "_source_observe_basis", {})
        if result is None or basis.get("kind") != "public_source_box_and_planned_frontier":
            return result
        old = np.asarray(basis["planned_indices"], dtype=int)
        new = np.asarray(request.get("planned_indices", []), dtype=int)
        layout = np.asarray(control.source_layout)
        if (new.shape != old.shape or not len(new) or new.min() < 0
                or new.max() >= len(layout)
                or len(np.unique(new)) != len(new)
                or not np.allclose(layout[new, 0], layout[new[0], 0])):
            return result
        if np.array_equal(old, new):
            return result
        shift = layout[new, :2].mean(0) - layout[old, :2].mean(0)
        position, rotation = result
        position = position.copy()
        position[:2] += shift
        center = np.asarray(basis["group_center"], dtype=float).copy()
        center[:2] += shift
        control._source_observe_basis = {
            **basis,
            "source_column": request["source_column"],
            "source_start_index": request["source_start_index"],
            "planned_indices": new.tolist(),
            "group_center": center.tolist(),
            "view_position": position.tolist(),
            "basis": "Current RGB-selected request, public source-box estimate and nominal layout",
        }
        key = control.batch_index, tuple(old), tuple(new)
        if key not in logged:
            logged.add(key)
            emit({
                "event": "observe_current_requested_source_window",
                "controller_step": control.total_steps,
                "batch": control.batch_index,
                "old_indices": old.tolist(),
                "requested_indices": new.tolist(),
                "view_shift_xy_m": shift.tolist(),
            })
        return position, rotation

    control._source_observation_target = observe

    def restore():
        control._source_observation_target = original

    return restore
