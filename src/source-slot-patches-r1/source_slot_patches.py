"""Sample source-relative RGB patches from learned endpoints and nominal public CAD."""

import cv2
import numpy as np


class SourceSlotSampler:
    def __init__(self, config):
        self.camera_position = np.asarray(config.cameras.front_position_m, dtype=float)
        backward = self.camera_position - np.asarray(config.cameras.workspace_target_m)
        backward /= np.linalg.norm(backward)
        right = np.cross([0.0, 0, 1], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        self.camera_rotation = np.column_stack([right, up, backward])
        self.focal_pixels = 128 / np.tan(np.deg2rad(config.cameras.front_fovy_deg) / 2)
        scene = config.cookie_transfer
        layout = np.asarray(scene.cookie_source_positions_m)
        columns = np.unique(layout[:, 0])
        self.pitch_m = float(
            np.median(np.diff(np.sort(layout[np.isclose(layout[:, 0], columns[0]), 1])))
        )
        self.top_z_m = scene.cookie_model_z_m + scene.cookie_half_size_m[2]
        self.local_x, self.local_y = np.meshgrid(
            np.linspace(-0.021, 0.021, 32),
            np.linspace(-1.25 * self.pitch_m, 1.25 * self.pitch_m, 16),
        )

    def project(self, points):
        local = (points - self.camera_position) @ self.camera_rotation
        depth = -local[..., 2]
        denominator = np.maximum(depth, 1e-5)
        pixels = np.stack(
            [
                127.5 + self.focal_pixels * local[..., 0] / denominator,
                127.5 - self.focal_pixels * local[..., 1] / denominator,
            ],
            axis=-1,
        )
        return pixels, depth

    def sample(self, image, endpoints):
        image, endpoints = np.asarray(image), np.asarray(endpoints, dtype=float)
        if (
            image.shape != (256, 256, 3)
            or image.dtype != np.uint8
            or endpoints.shape != (4,)
            or not np.isfinite(endpoints).all()
            or np.linalg.norm(endpoints[2:] - endpoints[:2]) <= 1e-6
        ):
            raise ValueError(
                "Require native front RGB256 and finite separated public XY endpoints"
            )
        column_axis = endpoints[2:] - endpoints[:2]
        column_axis /= np.linalg.norm(column_axis)
        row_axis = np.array([-column_axis[1], column_axis[0]])
        column_centers = endpoints[:2] + np.linspace(0, 1, 4)[:, None] * (
            endpoints[2:] - endpoints[:2]
        )
        centers_xy = (
            column_centers[:, None]
            + (np.arange(20)[None, :, None] - 2) * self.pitch_m * row_axis
        ).reshape(80, 2)
        centers = np.c_[centers_xy, np.full(80, self.top_z_m)]
        xy = (
            centers_xy[:, None, None]
            + self.local_x[None, :, :, None] * column_axis
            + self.local_y[None, :, :, None] * row_axis
        )
        world = np.concatenate(
            [xy, np.full((*xy.shape[:-1], 1), self.top_z_m)], axis=-1
        )
        pixels, depth = self.project(world)
        u, v = pixels[..., 0], pixels[..., 1]
        valid = ((u >= 0) & (u < 255) & (v >= 0) & (v < 255) & (depth > 0)).mean(
            axis=(1, 2)
        )
        patches = cv2.remap(
            image,
            u.reshape(-1, 32).astype(np.float32),
            v.reshape(-1, 32).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        ).reshape(80, 16, 32, 3)
        projected_centers, _ = self.project(centers)
        return patches, valid, projected_centers
