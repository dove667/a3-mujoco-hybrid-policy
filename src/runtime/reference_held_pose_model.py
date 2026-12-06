"""Compose learned payload orientation with the public grasp-reference rotation."""

import torch
from held_pose_model import HeldPoseModel

ARCHITECTURE = "public_grasp_reference_v1"


def grasp_rotation(features):
    quaternion = features[:, 51:55]
    norms = torch.linalg.vector_norm(quaternion, dim=1, keepdim=True)
    if (not torch.isfinite(quaternion).all() or (norms < .1).any() or (features[:, 55] < .5).any()):
        raise ValueError("Reference model requires a valid publicly captured grasp quaternion")
    w, x, y, z = (quaternion / norms).unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(-1, 3, 3)


class ReferenceHeldPoseModel(HeldPoseModel):
    def __init__(self, mode):
        super().__init__(mode)
        # A strict legacy loader must reject a factorized checkpoint.
        self.register_buffer("reference_rotation_schema", torch.tensor(1))

    def forward(self, features, images=None):
        raw = super().forward(features, images)
        columns = raw[:, 3:].reshape(-1, 2, 3).transpose(-1, -2)
        tool_columns = grasp_rotation(features).transpose(-1, -2) @ columns
        return torch.cat((raw[:, :3], tool_columns.transpose(-1, -2).flatten(-2)), dim=-1)
