"""Score source geometry projected into a public wrist image, without instance labels."""

import cv2
import numpy as np


def mask_statistics(probabilities, mask, gripper_mask):
    visible = (mask != 0) & (gripper_mask == 0)
    foreground = visible & (probabilities[1] + probabilities[2] >= 0.5)
    result = {
        "projected_pixels": int(np.count_nonzero(mask)),
        "visible_pixels": int(visible.sum()),
        "predicted_cookie_pixels": int(foreground.sum()),
    }
    for name, selected in (("visible", visible), ("predicted_cookie", foreground)):
        result[name + "_upright_mean"] = (
            float(probabilities[1][selected].mean()) if selected.any() else None
        )
        result[name + "_tilted_mean"] = (
            float(probabilities[2][selected].mean()) if selected.any() else None
        )
    return result


def projected_statistics(probabilities, points, camera, gripper_mask, project):
    height, width = probabilities.shape[1:]
    polygons, masks, rows = [], [], []
    for group in points:
        uv, depth = project(group, camera, (height, width))
        if not np.isfinite(uv).all() or np.any(depth <= 0) or np.max(np.abs(uv)) > 100000:
            return {
                "state": "unobserved",
                "reason": "requested geometry behind camera or projection invalid",
            }
        polygon = cv2.convexHull(np.rint(uv).astype(np.int32))
        area = float(cv2.contourArea(polygon))
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1)
        row = mask_statistics(probabilities, mask, gripper_mask)
        row["projected_area_px2"] = area
        row["in_frame_fraction"] = min(1.0, row["projected_pixels"] / max(area, 1))
        rows.append(row)
        masks.append(mask)
        polygons.append(uv)
    if not polygons:
        return {"state": "unobserved", "reason": "empty source group"}
    union = np.maximum.reduce(masks)
    hull = cv2.convexHull(np.rint(np.concatenate(polygons)).astype(np.int32))
    hull_mask = np.zeros_like(union)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    core = cv2.erode(union, np.ones((3, 3), np.uint8))
    union_stats = mask_statistics(probabilities, union, gripper_mask)
    return {
        "state": "measured" if union_stats["visible_pixels"] else "unobserved",
        "objects": rows,
        "union": union_stats,
        "hull": mask_statistics(probabilities, hull_mask, gripper_mask),
        "core": mask_statistics(probabilities, core, gripper_mask),
        "region_basis": "projected public fitted CAD geometry; predicted foreground and robot silhouette only",
    }
