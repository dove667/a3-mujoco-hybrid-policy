"""Offline supervision only; this module is never imported by the RGB predictor."""
import numpy as np

from target_scene_model import CENTER, SCALE

QUOTAS = (5, 10, 20)


def offline_target_labels(row):
    metadata = row["reset_metadata"]
    scenario = metadata.get("scenario") or {}
    poses = scenario.get("initial_target_bin_poses") or [{
        "position": metadata["target_bin_position"],
        "quaternion": metadata["target_bin_quaternion"],
    }]
    physical_capacity = row["offline_labels"]["capacity"]
    quotas = scenario.get("target_quotas", [physical_capacity])
    counts = scenario.get("initial_target_counts", [0] * len(poses))
    if len(poses) not in (1, 2) or len(quotas) != len(poses) or len(counts) != len(poses):
        raise ValueError("Unknown or inconsistent target-instance labels")
    order = sorted(range(len(poses)),
                   key=lambda i: (-poses[i]["position"][1], poses[i]["position"][0]))
    labels = {
        "count": np.asarray(len(poses) - 1, np.int64),
        "present": np.zeros(2, np.float32),
        "center": np.zeros((2, 2), np.float32),
        "yaw": np.zeros((2, 2), np.float32),
        "quota": np.zeros(2, np.int64),
        "occupied": np.zeros((2, 20), np.float32),
        "valid_slots": np.zeros((2, 20), np.float32),
    }
    if physical_capacity not in (10, 20):
        raise ValueError("Unknown physical slot layout")
    for slot, index in enumerate(order):
        pose = poses[index]
        q = np.asarray(pose["quaternion"])
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                         1 - 2 * (q[2] ** 2 + q[3] ** 2))
        labels["present"][slot] = 1
        labels["center"][slot] = (np.asarray(pose["position"][:2]) - CENTER) / SCALE
        labels["yaw"][slot] = [np.cos(2 * yaw), np.sin(2 * yaw)]
        labels["quota"][slot] = QUOTAS.index(quotas[index])
        labels["valid_slots"][slot, :physical_capacity] = 1
        if counts[index]:
            occupied = scenario.get("prefilled_slot_ids")
            if len(poses) != 1 or occupied is None or len(occupied) != counts[index]:
                raise ValueError("Need explicit offline initial occupied slots")
            if any(not 0 <= value < physical_capacity for value in occupied):
                raise ValueError("Occupied slot outside physical layout")
            labels["occupied"][slot, occupied] = 1
    return labels
