"""Use the supervised source-y predictor in the public pre-descent gate."""

import json

import numpy as np
import torch

import evaluate_native
from bench_narrow_single_grasp import NarrowSingleTransfer
from evaluate_deep_rgb import DeepRGBTransfer, SOURCE_PITCH_M
from instruction_policy import ROOT
from observation_policy import ObservationPolicy
from train_temporal_y import DeepSourceY, model_input, scene_context


class SupervisedDeepTransfer(DeepRGBTransfer):
    def reset(self, context):
        NarrowSingleTransfer.reset(self, context)
        self.deep_readout = None
        self.source_y = DeepSourceY().eval()
        checkpoint = ROOT / "source-pose-deep-grasp-2x10/temporal-y-model.pt"
        self.source_y.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def refresh_deep_goal(self, nine, observation, step):
        front = model_input([observation["observation.images.front"][:, :, ::-1]])
        wrist = model_input([observation["observation.images.right_wrist"][:, :, ::-1]])
        original = float(nine.pick.goal[1])
        context = torch.tensor([scene_context(observation["observation.eef_pose"][:3], original)],
                               dtype=torch.float32)
        correction = float(self.source_y(front, wrist, context)[0]) * 0.01
        accepted = np.isfinite(correction) and abs(correction) <= SOURCE_PITCH_M
        if accepted:
            goal = nine.pick.goal.copy()
            goal[1] += correction
            nine.pick.goal = goal
            nine.pick.geometry.goal = goal
        self.deep_readout = {"step": step, "original_y_m": original, "delta_y_m": correction,
                             "accepted": bool(accepted)}
        print(json.dumps({"event": "deep_supervised_refresh", **self.deep_readout}), flush=True)


class DeepSupervisedPolicy(ObservationPolicy):
    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        if task == "2x10" and column == 1 and first_grasp == 9:
            branch.geometry = SupervisedDeepTransfer(actor, branch.estimator, extended_reach=True)
        return branch


if __name__ == "__main__":
    evaluate_native.InstructionPolicy = DeepSupervisedPolicy
    evaluate_native.main()
