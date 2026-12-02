"""Give existing public-feedback controllers explicit packet destinations."""

import copy

import numpy as np


def nominal_target_grid(control):
    """Return nominal local slot centers; the public box pose supplies the world frame."""
    slots = np.asarray(control.slots, dtype=float)
    columns = np.unique(slots[:, 0])
    if len(columns) != 2:
        raise ValueError("Require the controller's nominal two-column target geometry")
    rows = [slots[np.isclose(slots[:, 0], x)] for x in columns]
    if len(rows[0]) != len(rows[1]):
        raise ValueError("Target column lengths differ")
    z = control.geometry.target_floor_z_m + 0.003 + control.half_size[2] + 0.002
    return np.stack(
        [np.c_[row[np.argsort(row[:, 1]), :2], np.full(len(row), z)] for row in rows]
    )


def _validated_operations(control, operations, initial_count):
    grid = nominal_target_grid(control)
    if (
        type(initial_count) is not int
        or not 0 <= initial_count <= grid.shape[0] * grid.shape[1]
        or not operations
    ):
        raise ValueError("Require nonempty operations and valid initial visual count")
    result = copy.deepcopy(operations)
    used_source, used_target = set(), set()
    for op in result:
        count, source = op["count"], op["source"]
        ids, rows = source["indices"], op["target_rows"]
        column = op["target_column"]
        if (
            type(count) is not int
            or not 1 <= count <= 5
            or op["target_index"] != 0
            or column not in (0, 1)
            or len(ids) != count
            or len(rows) != count
            or ids != list(range(ids[0], ids[0] + count))
            or not 0 <= ids[0] <= ids[-1] < 80
            or ids[0] // 20 != ids[-1] // 20
            or source["column"] != ids[0] // 20 + 1
            or source["start"] != ids[0] % 20
            or rows != list(range(rows[0], rows[0] + count))
            or not 0 <= rows[0] <= rows[-1] < grid.shape[1]
        ):
            raise ValueError("Invalid source or single-target contiguous destination")
        destination = {(column, row) for row in rows}
        if used_source.intersection(ids) or used_target.intersection(destination):
            raise ValueError("Repeated source or target reservation")
        center = np.asarray(op["center_local"], dtype=float)
        if center.shape != (3,) or not np.allclose(
            center, grid[column, rows].mean(axis=0), rtol=0, atol=1e-8
        ):
            raise ValueError("Destination differs from nominal local slot centers")
        used_source.update(ids)
        used_target.update(destination)
    if len(used_target) + initial_count > grid.shape[0] * grid.shape[1]:
        raise ValueError("Target reservations exceed nominal capacity")
    return result


class PacketControllerAdapter:
    def __init__(self, control, operations, initial_count, emit):
        self.control = control
        self.operations = operations
        self.initial_count = initial_count
        self.emit = emit
        self.original_request = control.perception_request
        self.original_place = control._place_pose
        self.original_placement_state = control._placement_state
        self.installed = False

    def operation(self):
        return self.operations[min(self.control.batch_index, len(self.operations) - 1)]

    def request(self):
        control = self.control
        op = self.operation()
        control.source_column = op["source"]["column"]
        result = self.original_request()
        result.update(
            source_column=op["source"]["column"],
            source_start_index=op["source"]["start"],
            planned_indices=list(op["source"]["indices"]),
            requested_indices=list(op["source"]["indices"]),
            count=op["count"],
            target_column=op["target_column"],
            target_instance=0,
            target_rows=list(op["target_rows"]),
            expected_target_count=self.initial_count
            + sum(control.batch_sizes[: control.batch_index + 1]),
        )
        result["placed_bounds_by_batch"] = [
            {
                **entry,
                "target_column": self.operations[entry["batch_index"]]["target_column"],
            }
            for entry in result["placed_bounds_by_batch"]
        ]
        return result

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        candidate = scene["target_box"]
        if control._target_box_reference is None:
            control._target_box_reference = copy.deepcopy(candidate)
        if not control._place_box_frozen:
            visible = candidate.get("visible", True) is not False and not candidate.get(
                "occluded", False
            )
            rim_visible = (
                candidate.get("anchor_confirmed", False)
                or float(candidate.get("visible_rim_fraction", 1.0) or 0.0) >= 0.65
            )
            if (
                visible
                and rim_visible
                and float(candidate.get("confidence", 0.0) or 0.0) >= 0.65
            ):
                control._target_box_reference = copy.deepcopy(candidate)
            if control.current_report is not None:
                control.current_report["target_box_reference"] = copy.deepcopy(
                    control._target_box_reference
                )
                control.current_report["target_box_reference_step"] = (
                    control.total_steps
                )
        box = control._target_box_reference
        yaw = float(box.get("yaw", 0.0))
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        local = np.asarray(self.operation()["center_local"], dtype=float)
        control._expected_local_center = local.copy()
        center = np.asarray(box["center"], dtype=float) + rotation @ (
            local + [0, 0, clearance]
        )
        tool_rotation = rotation @ control._held_cookie_local.T
        offset = (
            control._held_center_local
            if control._held_center_local is not None
            else control._group_offset
        )
        return center - tool_rotation @ offset, tool_rotation

    def placement_state(self, scene):
        placement = scene.get("placement") or {}
        if (
            not self.initial_count
            or placement.get("count_scope") == "batch"
            or placement.get("count") is None
        ):
            return self.original_placement_state(scene)
        normalized = {**placement, "count": placement["count"] - self.initial_count}
        state, detail = self.original_placement_state(
            {**scene, "placement": normalized}
        )
        return state, {
            **detail,
            "count": placement["count"],
            "initial_occupied_count": self.initial_count,
        }

    def restore(self):
        """Restore methods before resetting/reusing the controller; do not rewind history."""
        if not self.installed:
            return
        self.control.perception_request = self.original_request
        self.control._place_pose = self.original_place
        self.control._placement_state = self.original_placement_state
        del self.control.explicit_packet_adapter
        self.installed = False


def install_packet_operations(
    control, operations, *, max_steps, initial_occupied_count=0, emit=lambda event: None
):
    """Install before any controller action, on one currently selected visual target."""
    if (
        control.total_steps != 0
        or control.batch_index != 0
        or control.stage != "SELECT"
        or hasattr(control, "explicit_packet_adapter")
        or any(
            entry["attempts"] or entry["state"] != "planned"
            for entry in control.batch_ledger
        )
        or type(max_steps) is not int
        or max_steps < 1
    ):
        raise ValueError("Require an untouched controller and positive explicit budget")
    operations = _validated_operations(control, operations, initial_occupied_count)
    template = copy.deepcopy(control.batch_ledger[0])
    control.batch_sizes = [op["count"] for op in operations]
    control.batch_ledger = [
        {
            **copy.deepcopy(template),
            "batch_index": batch,
            "planned_count": op["count"],
            "planned_indices": list(op["source"]["indices"]),
            "held_batch_association_interval": [0, op["count"]],
        }
        for batch, op in enumerate(operations)
    ]
    control.set_budget(max_steps)
    adapter = PacketControllerAdapter(control, operations, initial_occupied_count, emit)
    control.perception_request = adapter.request
    control._place_pose = adapter.place_pose
    control._placement_state = adapter.placement_state
    control.explicit_packet_adapter = adapter
    adapter.installed = True
    emit(
        {
            "event": "install_public_variable_packet_operations",
            "operations": operations,
            "initial_occupied_count": initial_occupied_count,
            "input_contract": "Public visual source/target hypotheses, nominal CAD and own plan",
            "max_steps": max_steps,
        }
    )
    return adapter
