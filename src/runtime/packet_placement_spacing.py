"""Separate planned packets using public nominal box geometry and own reservations."""

import numpy as np


def spacing_offsets(adapter, inner_half_y, cookie_half_y):
    """Distribute an 8mm spread across each fully reserved empty target column."""
    if adapter.initial_count:
        raise ValueError("Require an initially empty target")
    operations = adapter.operations
    result = np.zeros(len(operations))
    coverage = []
    for column in (0, 1):
        indices = sorted(
            [i for i, op in enumerate(operations) if op["target_column"] == column],
            key=lambda i: operations[i]["target_rows"][0],
        )
        rows = [r for i in indices for r in operations[i]["target_rows"]]
        if not rows or rows != list(range(len(rows))):
            raise ValueError("Require complete contiguous target reservations")
        coverage.append(len(rows))
        if len(indices) == 1:
            continue
        spread = 0.004
        for i in indices:
            op = operations[i]
            center = float(op["center_local"][1])
            half_span = op["count"] * cookie_half_y
            margin = inner_half_y - 0.002 - abs(center) - half_span
            spread = min(spread, max(0.0, margin))
        result[indices] = np.linspace(-spread, spread, len(indices))
    if coverage[0] != coverage[1]:
        raise ValueError("Require both columns to reserve the same number of rows")
    return result


class PacketPlacementSpacing:
    """Offset the existing placement pose without changing sources or grip control."""

    def __init__(self, control, emit):
        adapter = control.explicit_packet_adapter
        inner_y = (float(control.geometry.target_bin_half_size_m[1])
                   - float(control.geometry.bin_wall_thickness_m))
        self.offsets = spacing_offsets(adapter, inner_y, float(control.half_size[1]))
        self.control, self.emit = control, emit
        self.original_place = control._place_pose
        self.wrapper = self.place_pose
        self.seen_batches = set()
        self.installed = True
        control._place_pose = self.wrapper

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        position, orientation = self.original_place(scene, clearance)
        shift = float(self.offsets[min(control.batch_index, len(self.offsets) - 1)])
        yaw = float(control._target_box_reference.get("yaw", 0.0))
        local_delta = np.array([0.0, shift, 0.0])
        world_delta = np.array([-np.sin(yaw) * shift, np.cos(yaw) * shift, 0.0])
        control._expected_local_center = np.asarray(control._expected_local_center) + local_delta
        if control.batch_index not in self.seen_batches:
            self.seen_batches.add(control.batch_index)
            self.emit({
                "event": "space_public_target_packet",
                "batch": control.batch_index, "motor": control.total_steps,
                "local_y_shift_m": shift, "world_shift_m": world_delta.tolist(),
                "input_contract": "Nominal box CAD,public target yaw,own explicit packet reservations",
            })
        return np.asarray(position) + world_delta, orientation

    def restore(self):
        if not self.installed:
            return
        if self.control._place_pose is not self.wrapper:
            raise ValueError("Another component replaced the packet placement hook")
        self.control._place_pose = self.original_place
        self.installed = False
