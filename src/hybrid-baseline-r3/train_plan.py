"""Fit matched count-conditioned and constant-conditioned decoder adapters."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from episode_data import KEYS, EpisodeReader
from lerobot.utils.constants import OBS_IMAGES
from plan_adapter import GraspPlanFiLM, first_grasp_from_instruction
from train import prepare

SEED = 67210
BATCH = 8
UPDATES = 400
LEARNING_RATE = 1e-3
ARM_MODES = {"blind": False, "plan": True}


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_roles(path):
    data = json.loads(path.read_text())
    for source, digest in data["sources"].items():
        if file_digest(source) != digest:
            raise ValueError(f"Source metadata changed: {source}")
    for row in (*data["train"], *data["validation"]):
        if first_grasp_from_instruction(row["task_instruction"]) != row["first_grasp_count"]:
            raise ValueError(f"Training instruction disagrees with native first grasp at {row['seed']}")
    return data


def draw(reader, rows, rng, step, size):
    by_count = defaultdict(list)
    for row in rows:
        by_count[row["first_grasp_count"]].append(row)
    counts = sorted(by_count)
    samples = []
    for index in range(size):
        position = (step - 1) * size + index
        count = counts[position % len(counts)]
        row = rng.choice(by_count[count])
        last = row["frames"] - 1
        if position % 4 < 2:
            start, stop = 0, min(180, last)
        else:
            start, stop = min(181, last), last
        samples.append((reader.get(row, rng.randint(start, stop)), count))
    return samples


def batch_for(samples, preprocess, actor, device):
    raw = {key: torch.stack([sample[key] for sample, _ in samples]) for key in KEYS}
    batch = preprocess(raw)
    batch[OBS_IMAGES] = [batch[key] for key in actor.config.image_features]
    counts = torch.tensor([count for _, count in samples], device=device)
    return batch, counts


def predict(actor, batch, counts, adapter=None):
    actor.set_task(torch.ones_like(counts))
    if adapter is None:
        return actor.model(batch)[0]
    adapter.counts = counts
    handle = actor.model.decoder.register_forward_pre_hook(adapter.condition_decoder)
    try:
        return actor.model(batch)[0]
    finally:
        handle.remove()


def action_loss(prediction, batch):
    weights = (~batch["action_is_pad"]).float()
    weights[:, :8] *= 2
    return ((prediction - batch["action"]).abs().mean(dim=2) * weights).sum() / weights.sum()


def evaluate(actor, preprocess, adapters, reader, rows, device):
    values = []
    with torch.no_grad():
        for row in rows:
            last = row["frames"] - 1
            frames = sorted({min(last, index) for index in (28, 60, 92, 130, last // 2, 3 * last // 4)})
            samples = [(reader.get(row, frame), row["first_grasp_count"]) for frame in frames]
            batch, real = batch_for(samples, preprocess, actor, device)
            scores = {"parent": action_loss(predict(actor, batch, real), batch).item()}
            for name, use_plan in ARM_MODES.items():
                counts = real if use_plan else torch.full_like(real, 5)
                scores[name] = action_loss(predict(actor, batch, counts, adapters[name]), batch).item()
            scores["plan_counterfactual_five"] = action_loss(
                predict(actor, batch, torch.full_like(real, 5), adapters["plan"]), batch).item()
            values.append({"seed": row["seed"], "profile": row["profile"],
                           "first_grasp_count": row["first_grasp_count"], "loss": scores})
    means = {key: sum(row["loss"][key] for row in values) / len(values) for key in values[0]["loss"]}
    return {"means": means, "episodes": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu" if args.preflight else "cuda")
    parent = Path("training-sft-dagger-expanded-19000/step-019000.pt")
    manifest_path = args.directory / "manifest.json"
    data = load_roles(manifest_path)
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    actor, preprocess, _ = prepare(saved["config"], device)
    actor.load_state_dict(saved["model"], strict=True)
    actor.requires_grad_(False).eval()
    del saved

    adapters = {name: GraspPlanFiLM(actor.config.dim_model).to(device) for name in ARM_MODES}
    adapters["blind"].load_state_dict(adapters["plan"].state_dict())
    optimizers = {name: torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE)
                  for name, adapter in adapters.items()}
    rng = random.Random(SEED)
    reader = EpisodeReader(max_open=24)
    size = 2 if args.preflight else BATCH
    for step in range(1, (1 if args.preflight else UPDATES) + 1):
        batch, real = batch_for(draw(reader, data["train"], rng, step, size), preprocess, actor, device)
        if step == 1:
            with torch.no_grad():
                parent_prediction = predict(actor, batch, real)
                for adapter in adapters.values():
                    torch.testing.assert_close(predict(actor, batch, real, adapter), parent_prediction, rtol=0, atol=0)
        for name, use_plan in ARM_MODES.items():
            adapter = adapters[name]
            counts = real if use_plan else torch.full_like(real, 5)
            loss = action_loss(predict(actor, batch, counts, adapter), batch)
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            if step == 1 and norm.item() == 0:
                raise ValueError(f"No behavior cloning gradient for {name}")
            optimizer.step()
            if step == 1 or step % 25 == 0:
                print(json.dumps({"arm": name, "step": step, "l1": loss.item(), "gradient_norm": norm.item()}), flush=True)

    if args.preflight:
        with torch.no_grad():
            correct = predict(actor, batch, real, adapters["plan"])
            wrong = predict(actor, batch, torch.full_like(real, 5), adapters["plan"])
            delta = (correct - wrong).abs().max().item()
            if delta <= 1e-7:
                raise ValueError("The grasp-plan conditioner does not affect the policy")
        print(json.dumps({"preflight": "passed", "condition_action_max_difference": delta, "grasp_counts": real.tolist()}))
        return

    for name, adapter in adapters.items():
        output = args.directory / f"{name}.pt"
        temporary = output.with_suffix(".tmp")
        torch.save({"parent": str(parent.resolve()), "adapter": adapter.state_dict(),
                    "use_instruction": ARM_MODES[name], "manifest_sha256": file_digest(manifest_path)}, temporary)
        temporary.replace(output)
    scores = evaluate(actor, preprocess, adapters, reader, data["validation"], device)
    (args.directory / "offline-validation.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
