"""Read a frozen dense source model using only wrist RGB and public fitted geometry."""

import numpy as np
import torch
from source_upright_roi import projected_statistics
from train_source_dense_context import SourceDenseModel
from v10_leaves_17e0363838a9.two5_inner.perception import _project


class PublicSourceUpright:
    def __init__(self, checkpoint):
        with torch.random.fork_rng(devices=[]):
            self.model = SourceDenseModel().eval()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(saved["weights"], strict=True)
        self.cutoff = float(saved["cutoffs"]["left_wrist"])
        self.cache_key, self.cache = None, None

    def probabilities(self, observation):
        key = float(observation["time"])
        if key != self.cache_key:
            image = np.asarray(observation["observation.images.left_wrist"])
            if image.shape != (256, 256, 3):
                raise ValueError("Wrist source model requires native256 RGB")
            rgb = torch.from_numpy(image.copy()).permute(2, 0, 1).float()[None] / 255
            with torch.inference_mode():
                self.cache = self.model(rgb).softmax(1)[0].numpy()
            self.cache_key = key
        return self.cache

    def score_fit(self, vision, observation, camera, fit):
        if fit is None:
            return {"state": "unobserved", "reason": "no fitted group"}
        half = np.asarray(vision.cookie_half)
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        points = (
            np.asarray(fit["centers"])[:, None, :] + (corners @ np.asarray(fit["rotation"]).T)[None]
        )
        gripper, _ = vision._v6_gripper_silhouette(camera, (256, 256, 3))
        result = projected_statistics(
            self.probabilities(observation), points, camera, gripper, _project
        )
        return {
            **result,
            "checkpoint_cutoff": self.cutoff,
            "fitted_tilt_deg": float(fit["tilt_deg"]),
        }
