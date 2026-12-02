"""Estimate a 2×5 regrasp goal from the reset and current front images."""


import cv2
import numpy as np
import torch

from audit_occupancy_geometry import next_contiguous
from fit_source import LABEL_CENTER, LABEL_SCALE, crop, make_model
from fit_source_occupancy import OccupancyEstimator, tensor_input

PITCH_M = 0.008827
PINCH_HEIGHT_M = 0.7639


class VisualRegraspGoal:
    def __init__(self, occupancy_path, reset_pose_path, device):
        self.device = device
        self.inventory = OccupancyEstimator().to(device).eval()
        parameters = torch.load(occupancy_path, map_location="cpu", weights_only=True)
        self.inventory.load_state_dict(parameters["weights"], strict=True)
        self.use_reset = parameters["use_reset"]
        self.reset_pose = make_model().to(device).eval()
        pose_weights = torch.load(reset_pose_path, map_location="cpu", weights_only=True)
        self.reset_pose.load_state_dict(pose_weights, strict=True)
        self.reset_image = None
        self.pose = None

    def inventory_crop(self, image):
        cropped = cv2.resize(image[65:175, 83:230], (96, 64), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(cropped).to(self.device).permute(2, 0, 1).float() / 255

    @torch.inference_mode()
    def observe_reset(self, observation):
        image = self.front(observation)
        self.reset_image = self.inventory_crop(image)
        bgr = image[:, :, ::-1]
        input_image = torch.from_numpy(crop(bgr)).to(self.device).permute(2, 0, 1).float()[None] / 255
        predicted = self.reset_pose(input_image)[0].cpu().numpy()
        self.pose = predicted * LABEL_SCALE + LABEL_CENTER

    @staticmethod
    def front(observation):
        image = np.asarray(observation["observation.images.front"])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8 or not image.any():
            raise ValueError("Expected a rendered uint8 front frame")
        return image

    def first_group(self, count=5):
        if self.pose is None:
            raise ValueError("The reset front frame must be read before the first goal")
        x, y, yaw = self.pose
        group = list(range(count))
        along_source = np.array([-np.sin(yaw), np.cos(yaw)])
        shift_m = (np.mean(group) - 2) * PITCH_M
        xy = np.array([x, y]) + shift_m * along_source
        return {"group": group, "source_pose_xy_yaw": self.pose.tolist(),
                "goal_xyz_m": [float(xy[0]), float(xy[1]), PINCH_HEIGHT_M]}

    @torch.inference_mode()
    def predict(self, observation):
        if self.reset_image is None:
            raise ValueError("A reset frame is required for source geometry")
        current = self.inventory_crop(self.front(observation))
        pair = tensor_input(torch.cat((current, self.reset_image), dim=0)[None], self.use_reset)
        task = torch.zeros(1, dtype=torch.long, device=self.device)
        missing = self.inventory(pair, task)[0].sigmoid().cpu().numpy()
        group = next_contiguous(missing < 0.5, 5)
        result = {"ranked_missing_probability": missing.tolist(), "group": group,
                  "source_pose_xy_yaw": self.pose.tolist(), "goal_xyz_m": None}
        if group:
            x, y, yaw = self.pose
            axis = np.array([-np.sin(yaw), np.cos(yaw)])
            xy = np.array([x, y]) + (np.mean(group) - 2) * PITCH_M * axis
            result["goal_xyz_m"] = [float(xy[0]), float(xy[1]), PINCH_HEIGHT_M]
        return result
