"""Follow a shifted recorded public wrist path for offline spacing diagnostics."""

import numpy as np


def shifted_reference_action(eef_pose, record, offset_world):
    command = np.asarray(record["action"], dtype=float).copy()
    reference = np.asarray(record["eef_pose_public"], dtype=float)[:3]
    measured = np.asarray(eef_pose, dtype=float)[:3]
    offset = np.asarray(offset_world, dtype=float)
    if command.shape != (14,) or offset.shape != (3,):
        raise ValueError("Require fourteen actions and a world XYZ offset")
    if not all(np.isfinite(x).all() for x in (command, reference, measured, offset)):
        raise ValueError("Require finite public-reference values")
    command[:3] = np.clip(command[:3] + (reference + offset - measured) / 0.025, -1, 1)
    return command
