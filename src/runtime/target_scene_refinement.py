"""Refine learned target instances using public RGB boundaries and nominal CAD."""
import cv2
import numpy as np
import torch

from target_scene_model import CENTER, SCALE, make_model, public_rgb_tensor, unpack_prediction


def angle_distance(left, right):
    return abs((left - right + np.pi / 2) % np.pi - np.pi / 2)


class PublicTargetSceneReader:
    def __init__(self, checkpoint):
        self.model = make_model().eval()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(saved["weights"])

    @torch.inference_mode()
    def read(self, observation):
        count_logits, instances = unpack_prediction(
            self.model(public_rgb_tensor(observation)[None])
        )
        probability = count_logits.softmax(-1)[0]
        count = int(probability.argmax()) + 1
        rows = []
        for item in instances[0, :count]:
            position = item[:2].numpy() * SCALE + CENTER
            yaw = .5 * float(torch.atan2(item[3], item[2]))
            quota_probability = item[24:27].softmax(-1)
            rows.append({
                "center_xy_m": position.tolist(), "yaw_rad_mod_pi": yaw % np.pi,
                "occupied_slot_probabilities": item[4:24].sigmoid().tolist(),
                "desired_count_prediction": (5, 10, 20)[int(quota_probability.argmax())],
                "desired_count_probability": float(quota_probability.max()),
            })
        return {"instance_count": count, "count_probability": float(probability.max()),
                "instances": rows}


def refine_target_regions(image, camera, coarse, plane_z):
    """Partition touching pale outlines by learned centers, then fit each outline."""
    if coarse["instance_count"] not in (1, 2):
        raise ValueError("Prototype supports one or two predicted target instances")
    centers = np.asarray([r["center_xy_m"] for r in coarse["instances"]])
    if centers.shape != (coarse["instance_count"], 2) or not np.isfinite(centers).all():
        raise ValueError("Invalid public position hypotheses")
    resolution, x_min, y_min = .001, -.2, -.1
    xs, ys = np.arange(x_min, .35, resolution), np.arange(y_min, .5, resolution)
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
    pale = ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 65)).astype(np.uint8) * 255
    pale[local[:, 2].reshape(xx.shape) >= 0] = 0
    pale = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grid = np.stack((xx, yy), axis=-1)
    nearest = np.linalg.norm(grid[:, :, None, :] - centers, axis=-1).argmin(-1)
    refined = []
    for index, original in enumerate(coarse["instances"]):
        mask = np.where(nearest == index, pale, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        choices = []
        for contour in contours:
            rectangle = cv2.minAreaRect(contour)
            sides = sorted(np.asarray(rectangle[1]) * resolution)
            center = np.asarray([x_min, y_min]) + np.asarray(rectangle[0]) * resolution
            distance = float(np.linalg.norm(center - centers[index]))
            area = cv2.contourArea(contour) * resolution**2
            ratio = area / max(sides[0] * sides[1], 1e-9)
            if not (.07 <= sides[1] <= .20 and .03 <= sides[0] <= .17
                    and ratio >= .45 and distance <= .04):
                continue
            corners = cv2.boxPoints(rectangle)
            edge = corners[1] - corners[0]
            first_yaw = float(np.arctan2(edge[1], edge[0]))
            yaw = min((first_yaw % np.pi, (first_yaw + np.pi / 2) % np.pi),
                      key=lambda value: angle_distance(value, original["yaw_rad_mod_pi"]))
            choices.append({
                "center_xy_m": center.tolist(), "yaw_rad_mod_pi": yaw,
                "short_side_m": float(sides[0]), "long_side_m": float(sides[1]),
                "contour_rectangle_area_fraction": float(ratio),
                "center_change_m": distance,
            })
        if choices:
            chosen = min(choices, key=lambda r: r["center_change_m"])
            refined.append({**original, **chosen, "geometry_status": "pale_instance_refined"})
        else:
            refined.append({**original, "geometry_status": "no_supported_region_keep_model"})
    return {"instance_count": coarse["instance_count"],
            "count_probability": coarse["count_probability"],
            "instances": refined, "plane_z_m": plane_z, "raster_resolution_m": resolution}
