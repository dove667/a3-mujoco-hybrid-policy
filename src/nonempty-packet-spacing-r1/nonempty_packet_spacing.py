"""Separate new packets from publicly inferred existing target contents."""
import numpy as np
from packet_placement_spacing import PacketPlacementSpacing


def nonempty_spacing_offsets(adapter, occupancy, inner_half_y, cookie_half_y, max_shift=.004):
    occupied = np.asarray(occupancy)
    values = np.asarray([inner_half_y, cookie_half_y, max_shift])
    if (occupied.shape != (2, 5) or occupied.dtype != np.bool_
            or int(occupied.sum()) != adapter.initial_count
            or not 0 < adapter.initial_count < 10 or not np.isfinite(values).all()
            or np.any(values <= 0)):
        raise ValueError("Require confident nonempty cap10 mask and finite positive CAD limits")
    operations = adapter.operations
    reserved = occupied.copy()
    for op in operations:
        column, rows = op["target_column"], op["target_rows"]
        if (column not in (0, 1) or not rows or rows != list(range(rows[0], rows[-1] + 1))
                or not 0 <= rows[0] <= rows[-1] < 5 or op["count"] != len(rows)
                or reserved[column, rows].any()):
            raise ValueError("Conflicting or invalid target reservation")
        center = np.asarray(op["center_local"])
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Invalid public nominal packet destination")
        reserved[column, rows] = True
    if not reserved.all():
        raise ValueError("Require a complete remaining-slot plan")
    offsets = np.zeros(len(operations))
    for column in (0, 1):
        empty = np.flatnonzero(~occupied[column])
        for run in np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1):
            if not len(run):
                continue
            indices = sorted([i for i, op in enumerate(operations)
                              if op["target_column"] == column and op["target_rows"][0] in run],
                             key=lambda i: operations[i]["target_rows"][0])
            if any(not set(operations[i]["target_rows"]).issubset(set(run)) for i in indices):
                raise ValueError("Packet crosses an occupied target slot")
            lower_fixed, upper_fixed = run[0] > 0, run[-1] < 4
            count = len(indices)
            if lower_fixed and upper_fixed:
                continue
            if lower_fixed:
                ratios = np.arange(1, count + 1) / count
            elif upper_fixed:
                ratios = -np.arange(count, 0, -1) / count
            elif count > 1:
                ratios = np.linspace(-1, 1, count)
            else:
                continue
            scale = max_shift
            for index, ratio in zip(indices, ratios, strict=True):
                if ratio == 0:
                    continue
                op = operations[index]
                center, half_span = float(op["center_local"][1]), op["count"] * cookie_half_y
                wall_margin = inner_half_y - .002 - np.sign(ratio) * center - half_span
                scale = min(scale, max(0., wall_margin) / abs(ratio))
            offsets[indices] = ratios * scale
    return offsets


class NonemptyPacketSpacing(PacketPlacementSpacing):
    def __init__(self, control, occupancy, emit):
        inner_y = (float(control.geometry.target_bin_half_size_m[1])
                   - float(control.geometry.bin_wall_thickness_m))
        self.offsets = nonempty_spacing_offsets(control.explicit_packet_adapter, occupancy,
                                               inner_y, float(control.half_size[1]))
        self.control, self.emit = control, emit
        self.original_place = control._place_pose
        self.wrapper = self.place_pose
        self.seen_batches = set()
        self.installed = True
        control._place_pose = self.wrapper
