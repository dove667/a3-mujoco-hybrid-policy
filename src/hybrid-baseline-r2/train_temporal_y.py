"""Learn longitudinal source alignment from the images immediately before descent."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import fit_source
from episode_data import EpisodeReader
from fit_two_view_lateral import model_input, tower

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAM_FRONT = "observation.images.front"
CAM_WRIST = "observation.images.right_wrist"


class DeepSourceY(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = tower()
        self.wrist = tower()
        self.output = nn.Sequential(nn.Linear(1604, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, front, wrist, context):
        observations = torch.cat((self.front(front), self.wrist(wrist), context), dim=1)
        return self.output(observations).flatten()


def to_bgr(image):
    rgb = image.permute(1, 2, 0).numpy() * 255
    return rgb.round().clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()


def scene_context(wrist_xyz, reset_y):
    return [(x - center) / scale for x, center, scale in zip(
        [*wrist_xyz, reset_y], [0.095, 0.345, 0.84, 0.355], [0.04, 0.08, 0.04, 0.03], strict=True,
    )]


def baseline_y(model, bgr):
    image = torch.from_numpy(fit_source.crop(bgr)).permute(2, 0, 1).float()[None] / 255
    with torch.inference_mode():
        pose = model(image)[0].numpy() * fit_source.LABEL_SCALE + fit_source.LABEL_CENTER
    return float(pose[1] + 12 * 0.008827 * np.cos(pose[2]))


def pack(rows):
    fronts, wrists, contexts, _, _, _ = zip(*rows, strict=True)
    return model_input(fronts), model_input(wrists), torch.tensor(contexts, dtype=torch.float32)


def summarize(errors):
    return {"median_mm": float(np.median(errors)), "p90_mm": float(np.percentile(errors, 90))}


def load_sample(episode, reader, baseline):
    row = {"root": episode["source"], "episode_index": episode["episode_index"], "frames": episode["episode_frames"]}
    reset = baseline_y(baseline, to_bgr(reader.get(row, 0)[CAM_FRONT]))
    for frame in episode["frames"]:
        sample = reader.get(row, frame)
        yield (to_bgr(sample[CAM_FRONT]), to_bgr(sample[CAM_WRIST]),
               scene_context(sample["observation.eef_pose"].numpy()[:3], reset),
               reset, episode["deep_nine_reset_xy_yaw"][1], episode["role"])


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(62317)
    manifest = HERE / "teacher-pre-descent-manifest.json"
    episodes = json.loads(manifest.read_text())["rows"]
    reader = EpisodeReader()
    baseline = fit_source.make_model().eval()
    base_weights = ROOT / "second-regrasp-film/reset-pose-2x10-weights/lr-3e-04-step-0400.pt"
    baseline.load_state_dict(torch.load(base_weights, weights_only=True, map_location="cpu"))
    rows = []
    for i, episode in enumerate(episodes, 1):
        rows.extend(load_sample(episode, reader, baseline))
        if i % 20 == 0:
            print(json.dumps({"decoded_episodes": i}), flush=True)
    front, wrist, context = pack(rows)
    resets = np.array([row[3] for row in rows])
    labels = np.array([row[4] for row in rows])
    train = np.array([row[5] == "train" for row in rows])
    ids = torch.from_numpy(np.flatnonzero(train))
    targets = torch.tensor((labels - resets) / 0.01, dtype=torch.float32)
    model = DeepSourceY()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for epoch in range(20):
        for batch in ids[torch.randperm(len(ids))].split(32):
            loss = nn.functional.smooth_l1_loss(model(front[batch], wrist[batch], context[batch]), targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 5 == 0:
            print(json.dumps({"epoch": epoch + 1, "loss": loss.item()}), flush=True)
    with torch.inference_mode():
        corrections = model.eval()(front[~train], wrist[~train], context[~train]).numpy() * 0.01
    baseline_errors = np.abs(resets[~train] - labels[~train]) * 1000
    candidate_errors = np.abs(resets[~train] + corrections - labels[~train]) * 1000
    result = {"training_frames": int(train.sum()), "validation_frames": int((~train).sum()),
              "label_scope": "native_reset_geometry", "reset": summarize(baseline_errors),
              "temporal": summarize(candidate_errors), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}

    witness = ROOT / "shared-hybrid-system/deep-descent-replay/87100405-v10-context.npz"
    with np.load(witness, allow_pickle=False) as sample:
        images = sample["images"]
        reset = baseline_y(baseline, images[0, 0, :, :, ::-1])
        exact = []
        for i in (1, 2):
            front = model_input([images[i, 0, :, :, ::-1]])
            wrist = model_input([images[i, 2, :, :, ::-1]])
            context = torch.tensor([scene_context(sample["wrist_pose"][i, :3], reset)], dtype=torch.float32)
            truth = float(sample["cookies_10_to_18_xyz"][i, :, 1].mean())
            with torch.inference_mode():
                adjusted = reset + float(model(front, wrist, context)[0]) * 0.01
            exact.append({"step": int(sample["steps"][i]), "reset_error_mm": (reset - truth) * 1000,
                          "temporal_error_mm": (adjusted - truth) * 1000})
        result["exact_replay_diagnostic"] = exact
    torch.save(model.state_dict(), HERE / "temporal-y-model.pt")
    with (HERE / "temporal-y-validation.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
