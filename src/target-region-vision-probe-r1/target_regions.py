"""Public-RGB target-region prototype using nominal camera calibration and CAD."""
import cv2
import numpy as np


def propose_target_regions(image, camera, plane_z):
    """Find all small pale bin outlines; preserve misses and extra hypotheses."""
    resolution = .001
    x_min, y_min = -.2, -.1
    xs = np.arange(x_min, .35, resolution)
    ys = np.arange(y_min, .5, resolution)
    xx, yy = np.meshgrid(xs, ys)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, plane_z)))
    local = (points - camera["pos"]) @ camera["rotation"]
    depth = np.maximum(-local[:, 2], 1e-6)
    h, w = image.shape[:2]
    focal = h / 2 / np.tan(np.deg2rad(camera["fovy"]) / 2)
    u = ((w - 1) / 2 + focal * local[:, 0] / depth).reshape(xx.shape)
    v = ((h - 1) / 2 - focal * local[:, 1] / depth).reshape(xx.shape)
    top = cv2.remap(image, u.astype(np.float32), v.astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    hsv = cv2.cvtColor(top, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 65)).astype(np.uint8) * 255
    mask[local[:, 2].reshape(xx.shape) >= 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals, rejected = [], []
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        sides = sorted(np.asarray(rect[1]) * resolution)
        area = cv2.contourArea(contour) * resolution**2
        ratio = area / max(sides[0] * sides[1], 1e-9)
        row = {"center_xy_m": [x_min + rect[0][0] * resolution,
                                y_min + rect[0][1] * resolution],
               "short_side_m": float(sides[0]), "long_side_m": float(sides[1]),
               "contour_rectangle_area_fraction": float(ratio)}
        if not (.09 <= sides[1] <= .16 and .035 <= sides[0] <= .15 and ratio >= .45):
            if area > .001:
                rejected.append(row)
            continue
        corners = cv2.boxPoints(rect)
        edges = np.roll(corners, -1, axis=0) - corners
        edge = edges[np.linalg.norm(edges, axis=1).argmax()]
        row["long_axis_yaw_rad_mod_pi"] = float(np.arctan2(edge[1], edge[0]) % np.pi)
        proposals.append(row)
    return {"regions": sorted(proposals, key=lambda r: tuple(r["center_xy_m"])),
            "rejected_large_components": rejected,
            "plane_z_m": plane_z, "raster_resolution_m": resolution}
