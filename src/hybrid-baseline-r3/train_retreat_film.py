"""Fit and cross-check a small decoder FiLM on verified first-deposit retreat actions."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch import nn

from audit_variable_grasp import recordings
from episode_data import EpisodeReader
from train import prepare
from train_plan import batch_for, file_digest
from variable_transport_counter import VariableTransportCounter

SENSOR_KEYS = ("observation.eef_pose", "observation.state", "observation.force")
CLEAN_SEED = 673611


class RetreatFiLM(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.shift = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, dimension))
        nn.init.zeros_(self.shift[-1].weight)
        nn.init.zeros_(self.shift[-1].bias)
        self.features = None

    def condition_decoder(self, decoder, _args):
        decoder.task = decoder.task + self.shift(self.features)


def make_features(observation):
    x, y, z = observation["observation.eef_pose"][:3]
    opening = observation["observation.state"][7]
    pad_a, pad_b = observation["observation.force"][12:14]
    return [(x - 0.10) / 0.06, (y - 0.11) / 0.06, (z - 0.80) / 0.05, opening,
            min(max(pad_a, 0), 4) / 4, min(max(pad_b, 0), 4) / 4]


def clean_windows(manifest):
    by_root = defaultdict(dict)
    for row in manifest:
        by_root[row["root"]][row["episode_index"]] = row
    windows = []
    for location, choices in by_root.items():
        for episode, observations in recordings(Path(location)):
            index = episode["episode_index"]
            if index not in choices:
                continue
            row = choices[index]
            detector = VariableTransportCounter()
            release = next((i for i, obs in enumerate(observations) if detector.observe(obs, i)), None)
            if release is None:
                raise ValueError(f"No native first release for seed {row['seed']}")
            end = min(release + 31, len(observations))
            windows.append((row, release, observations[release:end]))
    if len(windows) != len(manifest):
        raise ValueError("Some native retreat windows are missing")
    return windows


def correction_windows(directory):
    verified = json.loads((directory / "partial-recovery-manifest.json").read_text())["episodes"]
    receipts = json.loads((directory / "result.json").read_text())["cases"]
    verified_retreats = {row["seed"]: row for row in receipts if row["opening_delta"] == 0.0}
    windows = []
    for item in verified:
        if item["scope"] != "recovery_retreat_and_second_batch":
            continue
        receipt = verified_retreats[item["seed"]]
        phases = receipt["phase_transitions"]
        if [row["phase"] for row in phases[:2]] != ["VERTICAL_RETREAT", "SELECT_COOKIE"]:
            raise ValueError("Invalid native retreat phase boundary")
        frames = phases[1]["step"] - phases[0]["step"]
        columns = ["frame_index", *SENSOR_KEYS]
        data = Path(item["root"]) / "data"
        observations = sorted(
            (row for path in data.rglob("*.parquet") for row in pq.read_table(path, columns=columns).to_pylist()),
            key=lambda row: row["frame_index"],
        )
        if (item["frames"] != len(observations) or [row["frame_index"] for row in observations] != list(range(len(observations)))
                or not 0 < frames < len(observations) or not receipt["all_first_batch_retained"]):
            raise ValueError(f"Retreat length or native verification did not match seed {item['seed']}")
        windows.append((item, 0, observations[:frames]))
    if len(windows) != 2:
        raise ValueError("Expected two independent verified learner-state retreats")
    return windows


def get_batch(reader, preprocess, actor, windows, offsets, device):
    examples = []
    features = []
    remaining = []
    for (episode, start, observations), offset in zip(windows, offsets, strict=True):
        examples.append((reader.get(episode, start + offset), 0))
        features.append(make_features(observations[offset]))
        remaining.append(len(observations) - offset)
    batch, counts = batch_for(examples, preprocess, actor, device)
    extent = torch.tensor(remaining, device=device)
    steps = torch.arange(batch["action"].shape[1], device=device)
    batch["action_is_pad"] = batch["action_is_pad"] | (steps[None] >= extent[:, None])
    return batch, torch.ones_like(counts), torch.tensor(features, dtype=torch.float32, device=device)


def predict(actor, batch, task, adapter=None, features=None):
    actor.set_task(task)
    if adapter is None:
        return actor.model(batch)[0]
    adapter.features = features
    handle = actor.model.decoder.register_forward_pre_hook(adapter.condition_decoder)
    try:
        return actor.model(batch)[0]
    finally:
        handle.remove()


def loss(prediction, batch):
    weight = (~batch["action_is_pad"]).float()
    weight[:, 8:] = 0
    errors = (prediction - batch["action"]).abs().mean(dim=-1)
    return (errors * weight).sum() / weight.sum()


def evaluate(reader, preprocess, actor, adapter, windows, device):
    values = []
    with torch.inference_mode():
        for window in windows:
            frames = len(window[2])
            offsets = [0, frames // 3, 2 * frames // 3, frames - 1]
            batch, task, features = get_batch(reader, preprocess, actor, [window] * len(offsets), offsets, device)
            values.append({
                "seed": window[0]["seed"], "frames": frames,
                "baseline_l1": float(loss(predict(actor, batch, task), batch)),
                "candidate_l1": float(loss(predict(actor, batch, task, adapter, features), batch)),
            })
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--checkpoints", nargs="+", type=int)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error("--updates must be positive")
    checkpoints = sorted(set(args.checkpoints or (args.updates,)))
    if min(checkpoints) <= 0 or max(checkpoints) != args.updates:
        parser.error("Checkpoints must be positive and end at --updates")
    if args.checkpoints and args.output_directory is None:
        parser.error("Provide an output directory to keep separate checkpoints")
    directory = Path(__file__).resolve().parent
    root = directory.parent
    labels_path = root / "plan-conditioned-film/stage-labels-6-8.json"
    labels = json.loads(labels_path.read_text())
    train_clean = clean_windows(labels["train"])
    validate_clean = clean_windows(labels["validation"])
    repairs = correction_windows(directory)
    roles = [{item[0]["seed"] for item in windows} for windows in (train_clean, validate_clean, repairs)]
    if any(roles[i] & roles[j] for i in range(len(roles)) for j in range(i)):
        raise ValueError("The native split and source learner correction seeds overlap")

    torch.set_num_threads(2)
    device = torch.device(args.device)
    checkpoint = root / "training-sft-dagger-expanded-19000/step-019000.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor, preprocess, _ = prepare(saved["config"], device)
    actor.load_state_dict(saved["model"], strict=True)
    actor.requires_grad_(False).eval()
    del saved
    reader = EpisodeReader(max_open=12)
    output_directory = args.output_directory
    if output_directory is not None:
        output_directory.mkdir(exist_ok=False)
    provenance = {str(source.relative_to(root)): file_digest(source) for source in (
        checkpoint, labels_path, directory / "partial-recovery-manifest.json", directory / "result.json",
        Path(__file__).resolve(),
    )}
    folds = []
    for held in range(2):
        torch.manual_seed(CLEAN_SEED)
        rng = random.Random(CLEAN_SEED)
        adapter = RetreatFiLM(actor.config.dim_model).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
        evaluations = []
        for update in range(1, args.updates + 1):
            windows = [repairs[1 - held], rng.choice(train_clean)]
            offsets = [rng.randrange(len(window[2])) for window in windows]
            batch, task, features = get_batch(reader, preprocess, actor, windows, offsets, device)
            predicted = predict(actor, batch, task, adapter, features)
            if update == 1:
                torch.testing.assert_close(predicted, predict(actor, batch, task), rtol=0, atol=0)
            value = loss(predicted, batch)
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            if update == 1 and norm.item() == 0:
                raise ValueError("The retreat FiLM received no gradient")
            optimizer.step()
            if update == 1 or update % 8 == 0:
                print(json.dumps({"heldout_seed": repairs[held][0]["seed"], "update": update,
                                  "l1": value.item(), "gradient_norm": norm.item()}), flush=True)
            if update in checkpoints:
                adapter.eval()
                seed = repairs[held][0]["seed"]
                result = {
                    "update": update, "train_recovery_seed": repairs[1 - held][0]["seed"],
                    "heldout_recovery": evaluate(reader, preprocess, actor, adapter, [repairs[held]], device)[0],
                    "heldout_native": evaluate(reader, preprocess, actor, adapter, validate_clean, device),
                }
                if output_directory is not None:
                    weight_path = output_directory / f"heldout-{seed}-step-{update:04d}.pt"
                    temp = weight_path.with_suffix(".tmp")
                    torch.save({"adapter": adapter.state_dict(), "parent": str(checkpoint),
                                "provenance": provenance, "train_recovery_seed": repairs[1 - held][0]["seed"],
                                "heldout_recovery_seed": seed, "update": update}, temp)
                    temp.replace(weight_path)
                    result["weight_path"] = str(weight_path)
                print(json.dumps({"event": "validation", "update": update,
                                  "recovery": result["heldout_recovery"]}), flush=True)
                evaluations.append(result)
                adapter.train()
        folds.append(evaluations[-1] | {"checkpoints": evaluations})
    output = (output_directory or directory) / "retreat-film-offline.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps({"checkpoint": str(checkpoint), "provenance": provenance, "updates_per_fold": args.updates,
                                "train_native_count": len(train_clean), "validation_native_count": len(validate_clean),
                                "folds": folds}, indent=2) + "\n")
    temp.replace(output)


if __name__ == "__main__":
    main()
