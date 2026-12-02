"""Fit a shared MoE-ACT decoder adapter for second grasp and lift."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from episode_data import EpisodeReader
from train import prepare
from train_plan import file_digest
from train_retreat_film import get_batch, predict
from train_second_transport import CLIPS, make_window

SEED = 673420
HORIZON = 8
FOLDS = ((655101, 673088), (671300, 673052))
RATES = (3e-4, 1e-3)
CHECKPOINTS = (48, 144)


class RegraspFiLM(nn.Module):
    """Condition the frozen decoder on the observed wrist and grasp progress."""

    def __init__(self, dimension):
        super().__init__()
        self.shift = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, dimension))
        nn.init.zeros_(self.shift[-1].weight)
        nn.init.zeros_(self.shift[-1].bias)
        self.features = None

    def condition_decoder(self, decoder, _args):
        decoder.task = decoder.task + self.shift(self.features)


def feature_tensor(retreat_features, task, elapsed):
    wrist = retreat_features[:, :3]
    converted = torch.stack((
        wrist[:, 0],
        wrist[:, 1] - 3.4,
        wrist[:, 2],
    ), dim=1)
    return torch.cat((converted, retreat_features[:, 3:], task[:, None].float(), elapsed[:, None]), dim=1)


def load(path):
    return json.loads(path.read_text())


def windows(root):
    output = []
    inputs = []
    for clip in CLIPS:
        location = root / "recovery-handoff-data" / clip
        attempt_file = location / "attempt.json"
        metadata_file = location / "a3_episode_metadata.jsonl"
        receipt = load(attempt_file)
        (episode,) = [json.loads(line) for line in metadata_file.read_text().splitlines()]
        if not receipt["admitted"] or not receipt["report"]["success"] or receipt["report"]["seed"] != episode["seed"]:
            raise ValueError(f"Unverified 2×5 clip {clip}")
        transitions = {row["phase"]: row["step"] - receipt["correction_step"]
                       for row in receipt["phase_transitions"]}
        row = {"root": str(location), "seed": episode["seed"], "episode_index": episode["episode_index"],
               "frames": episode["frames"], "task_id": 0, "clip": clip}
        output.append(make_window(row, transitions["PRE_CLOSE"], transitions["MOVE_TO_SLOT"]))
        inputs.extend((attempt_file, metadata_file))
        inputs.extend(sorted((location / "data").rglob("*.parquet")))

    manifest = root / "target-clearing-2x10/second-regrasp-manifest.json"
    inputs.append(manifest)
    for asset in load(manifest)["episodes"]:
        phases = asset["regrasp_phases"]
        row = {**asset, "task_id": 1, "clip": asset["dataset"]}
        output.append(make_window(row, phases[0]["first_frame"], phases[-1]["end_frame_exclusive"]))
        for file, expected in asset["data_sha256"].items():
            path = Path(file)
            if file_digest(path) != expected:
                raise ValueError(f"Correction data changed: {path}")
            inputs.append(path)
    return output, inputs


def prepare_batch(reader, preprocess, actor, examples, offsets, device):
    batch, _, observation = get_batch(reader, preprocess, actor, examples, offsets, device)
    task = torch.tensor([window[0]["task_id"] for window in examples], device=device)
    elapsed = torch.tensor(offsets, dtype=torch.float32, device=device) / 144
    return batch, task, feature_tensor(observation, task, elapsed)


def error_components(output, batch):
    mask = (~batch["action_is_pad"][:, :HORIZON]).float()
    errors = (output[:, :HORIZON] - batch["action"][:, :HORIZON]).abs()
    def masked_mean(values):
        return (values * mask).sum() / mask.sum()

    return {
        "left_joint_l1": masked_mean(errors[..., :7].mean(dim=-1)),
        "left_grip_l1": masked_mean(errors[..., 7]),
        "right_l1": masked_mean(errors[..., 8:].mean(dim=-1)),
    }


@torch.inference_mode()
def evaluate(reader, preprocess, actor, adapter, heldout, device):
    scores = []
    for window in heldout:
        offsets = list(range(0, len(window[2]), 12))
        batch, task, features = prepare_batch(reader, preprocess, actor, [window] * len(offsets), offsets, device)
        prior = predict(actor, batch, task)
        adapted = predict(actor, batch, task, adapter, features)
        scores.append({"task": window[0]["task_id"], "seed": window[0]["seed"], "samples": len(offsets),
                       "baseline": {key: float(value) for key, value in error_components(prior, batch).items()},
                       "candidate": {key: float(value) for key, value in error_components(adapted, batch).items()}})
    return scores


def fit(reader, preprocess, actor, corrections, heldout, rate, updates, checkpoint, provenance, destination, device):
    train = [[window for window in corrections if window[0]["task_id"] == task and window[0]["seed"] not in heldout]
             for task in (0, 1)]
    test = [window for window in corrections if window[0]["seed"] in heldout]
    if [window[0]["task_id"] for window in test] != [0, 1] or any(not windows for windows in train):
        raise ValueError(f"Invalid task-balanced fold {heldout}")
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    adapter = RegraspFiLM(actor.config.dim_model).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=rate, weight_decay=0.01)
    entries = []
    for step in range(1, updates + 1):
        examples = [rng.choice(group) for group in train for _ in range(2)]
        offsets = [rng.randrange(len(window[2])) for window in examples]
        batch, task, features = prepare_batch(reader, preprocess, actor, examples, offsets, device)
        active = predict(actor, batch, task, adapter, features)
        with torch.no_grad():
            prior = predict(actor, batch, task)
        if step == 1:
            torch.testing.assert_close(active, prior, atol=0, rtol=0)
        parts = error_components(active, batch)
        right_drift = (active[:, :HORIZON, 8:] - prior[:, :HORIZON, 8:]).square().mean()
        objective = parts["left_joint_l1"] + 0.5 * parts["left_grip_l1"] + 0.25 * parts["right_l1"] + 0.1 * right_drift
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True))
        if step == 1 and gradient == 0:
            raise ValueError("No gradient reached the regrasp adapter")
        optimizer.step()
        if step == 1 or step in CHECKPOINTS:
            print(json.dumps({"heldout": heldout, "rate": rate, "step": step,
                              "objective": float(objective.detach()), "gradient": gradient}), flush=True)
        if step in CHECKPOINTS or step == updates:
            scores = evaluate(reader, preprocess, actor, adapter, test, device)
            result = {"heldout": heldout, "rate": rate, "step": step, "scores": scores}
            if destination is not None:
                path = destination / f"heldout-{heldout[0]}-{heldout[1]}-lr-{rate:.0e}-step-{step:04d}.pt"
                temp = path.with_suffix(".tmp")
                torch.save({"parent": str(checkpoint), "adapter": adapter.state_dict(), "phase": "second_regrasp",
                            "heldout": heldout, "rate": rate, "step": step, "provenance": provenance}, temp)
                temp.replace(path)
                result["weights"] = str(path)
            print(json.dumps(result), flush=True)
            entries.append(result)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "training-sft-dagger-expanded-19000/step-019000.pt"
    corrections, artifacts = windows(root)
    sources = [checkpoint, Path(__file__).resolve(), *artifacts,
               root / "second-grasp-film/train_second_transport.py",
               root / "target-clearing-2x10/train_retreat_film.py"]
    provenance = {str(path.relative_to(root)): file_digest(path) for path in sources}
    torch.set_num_threads(2)
    device = torch.device("cpu" if args.preflight else "cuda")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor, preprocess, _ = prepare(saved["config"], device)
    actor.load_state_dict(saved["model"], strict=True)
    actor.requires_grad_(False).eval()
    del saved
    reader = EpisodeReader(max_open=10)
    if args.preflight:
        fit(reader, preprocess, actor, corrections, FOLDS[0], RATES[0], 1, checkpoint, provenance, None, device)
        return
    output = Path(__file__).resolve().parent / "weights"
    output.mkdir(exist_ok=False)
    rows = [
        fit(reader, preprocess, actor, corrections, heldout, rate, CHECKPOINTS[-1],
            checkpoint, provenance, output, device)
        for heldout in FOLDS for rate in RATES
    ]
    summary = output / "summary.json"
    summary.with_suffix(".tmp").write_text(json.dumps({"experiments": rows, "provenance": provenance}, indent=2) + "\n")
    summary.with_suffix(".tmp").replace(summary)


if __name__ == "__main__":
    main()
