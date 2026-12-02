"""Preserve the initial public model inputs exactly without episode metadata."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def save_public_initial_rgb(observation, folder):
    folder = Path(folder)
    images = {}
    for camera in ("front", "left_wrist", "right_wrist"):
        rgb = np.asarray(observation["observation.images." + camera])
        path = folder / ("initial-public-" + camera + ".png")
        if path.exists():
            raise FileExistsError("Initial public image already captured")
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError("Could not preserve initial public image")
        images[camera] = {
            "path": path.name, "shape": list(rgb.shape), "dtype": str(rgb.dtype),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rgb_pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        }
    record = {"instruction": "Fill in the box", "images": images}
    for key in ("observation.state", "observation.eef_pose", "observation.force"):
        record[key] = np.asarray(observation[key]).tolist()
    (folder / "initial-public-rgb.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
