"""Fit a 2×5 decoder FiLM for the transport and deposit of the second grasp."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch

from episode_data import EpisodeReader
from train import prepare
from train_plan import file_digest
from train_retreat_film import SENSOR_KEYS, RetreatFiLM, get_batch, loss, predict

SEED = 671582
CHECKPOINTS = (24, 96)
CLIPS = (
    "advanced-630003", "additional-clips/medium-630003", "additional-clips/medium-655101",
    "additional-2x5/video/basic-671300",
)


def samples(path, index):
    rows = []
    for data in sorted((Path(path) / "data").rglob("*.parquet")):
        batch = pq.read_table(data, columns=["episode_index", "frame_index", *SENSOR_KEYS])
        rows.extend(row for row in batch.to_pylist() if row["episode_index"] == index)
    return sorted(rows, key=lambda row: row["frame_index"])


def make_window(row, start, end):
    observations = samples(row["root"], row["episode_index"])
    if ([item["frame_index"] for item in observations] != list(range(row["frames"]))
            or not 0 <= start < end <= len(observations)):
        raise ValueError(f"Invalid recorded frame or phase boundary at seed {row['seed']}")
    return row, start, observations[start:end]


def correction_windows(root):
    values = []
    evidence = {}
    for name in CLIPS:
        path = root / "recovery-handoff-data" / name
        attempt_path = path / "attempt.json"
        audit_path = path / "audit.json"
        metadata = path / "a3_episode_metadata.jsonl"
        attempt = json.loads(attempt_path.read_text())
        audit = json.loads(audit_path.read_text())
        (episode,) = [json.loads(line) for line in metadata.read_text().splitlines()]
        if (not attempt["admitted"] or audit["episodes"] != 1 or episode["frames"] != audit["frames"]
                or attempt["report"]["seed"] != episode["seed"]):
            raise ValueError(f"Expected the audited second-group correction at {path}")
        phase = next(item["step"] for item in attempt["phase_transitions"] if item["phase"] == "LIFT")
        start = phase - attempt["correction_step"]
        row = {"root": str(path), "seed": episode["seed"], "episode_index": episode["episode_index"],
               "frames": episode["frames"], "profile": attempt["report"]["randomization"]["profile"]}
        values.append(make_window(row, start, row["frames"]))
        for entry in (attempt_path, audit_path, metadata):
            evidence[str(entry.relative_to(root))] = file_digest(entry)
    return values, evidence


def native_windows(path, validation):
    data = json.loads(path.read_text())["episodes"]
    result = []
    for heldout, count in ((False, 16), (True, 4)):
        split = []
        for profile in ("basic", "medium", "advanced"):
            available = [row for row in data if row["profile"] == profile and len(row["windows"]) == 2
                         and (row["seed"] in validation) == heldout]
            available.sort(key=lambda row: row["seed"])
            if len(available) < count:
                raise ValueError(f"Missing {profile} native 2×5 examples")
            rng = random.Random(SEED)
            for row in rng.sample(available, count):
                second = row["windows"][1]
                split.append(make_window(row, second["grip_secured"], min(row["frames"], second["grip_released"] + 12)))
        result.append(split)
    return result


def batch_for(reader, preprocess, actor, windows, offsets, device):
    batch, task, features = get_batch(reader, preprocess, actor, windows, offsets, device)
    # The shared window loader defaults to the 2x10 task token.
    return batch, torch.zeros_like(task), features


def evaluate(reader, preprocess, actor, adapter, windows, device):
    rows = []
    with torch.inference_mode():
        for window in windows:
            length = len(window[2])
            offsets = [min(length - 1, n * length // 4) for n in range(4)]
            batch, task, features = batch_for(reader, preprocess, actor, [window] * 4, offsets, device)
            rows.append({"seed": window[0]["seed"], "profile": window[0]["profile"], "frames": length,
                         "baseline_l1": float(loss(predict(actor, batch, task), batch)),
                         "candidate_l1": float(loss(predict(actor, batch, task, adapter, features), batch))})
    return rows


def main():
    experiment = Path(__file__).resolve().parent
    root = experiment.parent
    output = experiment / "second-transport-validation"
    output.mkdir(exist_ok=False)
    checkpoint = root / "training-sft-dagger-expanded-19000/step-019000.pt"
    windows_path = root / "sft-2x5-grasp-windows/windows.json"
    validation_path = root / "source-group-probe/validation.json"
    correction, source_digests = correction_windows(root)
    native_train, native_val = native_windows(windows_path, set(json.loads(validation_path.read_text())["validation_seeds"]))
    groups = [{row[0]["seed"] for row in values} for values in (correction, native_train, native_val)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Native and learner correction seeds overlap")
    provenance = source_digests | {str(path.relative_to(root)): file_digest(path) for path in (
        checkpoint, windows_path, validation_path, Path(__file__).resolve(),
        root / "target-clearing-2x10/train_retreat_film.py",
    )}
    torch.set_num_threads(2)
    device = torch.device("cuda")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor, preprocess, _ = prepare(saved["config"], device)
    actor.load_state_dict(saved["model"], strict=True)
    actor.requires_grad_(False).eval()
    del saved
    reader = EpisodeReader(max_open=12)
    folds = []
    for seed in sorted(groups[0]):
        train = [window for window in correction if window[0]["seed"] != seed]
        test = [window for window in correction if window[0]["seed"] == seed]
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        adapter = RetreatFiLM(actor.config.dim_model).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
        records = []
        for step in range(1, CHECKPOINTS[-1] + 1):
            windows = [train[(step - 1) % len(train)], rng.choice(native_train)]
            offsets = [rng.randrange(len(window[2])) for window in windows]
            batch, task, features = batch_for(reader, preprocess, actor, windows, offsets, device)
            active = predict(actor, batch, task, adapter, features)
            if step == 1:
                torch.testing.assert_close(active, predict(actor, batch, task), atol=0, rtol=0)
            objective = loss(active, batch)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True).item()
            if step == 1 and grad == 0:
                raise ValueError("No gradient on the placement FiLM")
            optimizer.step()
            if step == 1 or step % 24 == 0:
                print(json.dumps({"seed": seed, "step": step, "train_l1": objective.item(), "gradient_norm": grad}), flush=True)
            if step in CHECKPOINTS:
                validation = {
                    "step": step, "heldout_corrections": evaluate(reader, preprocess, actor, adapter, test, device),
                    "heldout_native": evaluate(reader, preprocess, actor, adapter, native_val, device),
                }
                print(json.dumps({"event": "validation", "seed": seed, **validation}), flush=True)
                dest = output / f"heldout-{seed}-step-{step:04d}.pt"
                temp = dest.with_suffix(".tmp")
                torch.save({"parent": str(checkpoint), "adapter": adapter.state_dict(),
                            "phase": "2x5_second_transport", "heldout_seed": seed,
                            "provenance": provenance, "step": step}, temp)
                temp.replace(dest)
                validation["weights"] = str(dest)
                records.append(validation)
        folds.append({"heldout_seed": seed, "training_recovery_seeds": sorted({row[0]["seed"] for row in train}),
                      "checkpoints": records})
    result = {"provenance": provenance, "native_train_count": len(native_train),
              "native_validation_count": len(native_val), "folds": folds}
    temp = output / "summary.tmp"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(output / "summary.json")


if __name__ == "__main__":
    main()
