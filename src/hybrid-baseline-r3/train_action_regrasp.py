"""Fit bounded action FiLM on locally verified second-grasp corrections."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from episode_data import EpisodeReader
from train import prepare
from train_plan import file_digest
from train_regrasp_film import FOLDS, prepare_batch, windows
from train_retreat_film import predict
from train_second_transport import make_window

SEED = 673421
PREFIX = 8
ACTIVE_STEPS = 144
CHECKPOINTS = (80, 240)
LEARNING_RATES = (1e-3, 3e-3)


class ActionRegraspFiLM(nn.Module):
    def __init__(self, feature_count=8):
        super().__init__()
        self.modulation = nn.Sequential(nn.Linear(feature_count, 96), nn.SiLU(), nn.Linear(96, 2 * PREFIX * 8))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, actions, features):
        gain, bias = self.modulation(features).reshape(-1, 2, PREFIX, 8).unbind(dim=1)
        left = actions[..., :8] * (1 + 0.25 * gain.tanh()) + 1.5 * bias.tanh()
        return torch.cat((left, actions[..., 8:]), dim=-1)


def load(path):
    return json.loads(path.read_text())


def natural_windows(root):
    directory = root / "second-regrasp-film/natural-source-lift-clips"
    examples = []
    provenance = []
    for audit in sorted(directory.glob("*/audit.json")):
        proof = load(audit)
        metadata = audit.with_name("a3_episode_metadata.jsonl")
        (episode,) = [json.loads(line) for line in metadata.read_text().splitlines()]
        frames = proof["lift_complete_step"] - proof["handoff_step"]
        if (episode["success"] is not None or frames != episode["frames"] or proof["frames"] != frames
                or len(proof["first_payload_retained_ids"]) != 5
                or len(proof["second_payload_lifted_ids"]) != 5
                or min(proof["second_payload_lift_heights_m"]) <= 0.070):
            raise ValueError(f"Natural source recording failed partial-episode admission: {audit}")
        case = {"root": str(audit.parent), "seed": proof["seed"], "task_id": 0,
                "episode_index": episode["episode_index"], "frames": frames, "profile": proof["profile"]}
        examples.append(make_window(case, 0, frames))
        provenance.extend((audit, metadata, *sorted((audit.parent / "data").rglob("*.parquet"))))
    return examples, provenance


@torch.inference_mode()
def cache(reader, preprocess, actor, window, device, stride):
    offsets = list(range(0, len(window[2]), stride))
    chunks = []
    for index in range(0, len(offsets), 8):
        anchors = offsets[index:index + 8]
        raw, task, features = prepare_batch(reader, preprocess, actor, [window] * len(anchors), anchors, device)
        chunks.append({"actions": predict(actor, raw, task)[:, :PREFIX], "expert": raw["action"][:, :PREFIX],
                       "features": features, "valid": ~raw["action_is_pad"][:, :PREFIX]})
    arrays = {key: torch.cat([part[key] for part in chunks]) for key in chunks[0]}
    return {key: value.cpu() for key, value in arrays.items()}


def combine(clips, device):
    return {key: torch.cat([clip[key] for clip in clips]).to(device) for key in clips[0]}


def score(actions, batch):
    errors = (actions[..., :8] - batch["expert"][..., :8]).abs()
    mask = batch["valid"]
    joints = errors[..., :7].mean(dim=-1)
    gripper = errors[..., 7]
    return {
        "joints": joints[mask].mean(),
        "gripper": gripper[mask].mean(),
    }


def metrics(adapter, examples):
    rows = []
    with torch.inference_mode():
        for task, seed, batch in examples:
            target = adapter(batch["actions"], batch["features"])
            rows.append({"task": task, "seed": seed,
                         "baseline": {key: float(value) for key, value in score(batch["actions"], batch).items()},
                         "candidate": {key: float(value) for key, value in score(target, batch).items()}})
    return rows


def train_fold(train, validation, heldout, rate, updates, device, output, parent, provenance, *, conditioning=None):
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED)
    feature_count = train[0]["features"].shape[-1]
    if any(group["features"].shape[-1] != feature_count for group in train):
        raise ValueError("Training groups use inconsistent conditioning")
    adapter = ActionRegraspFiLM(feature_count).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=rate, weight_decay=0.02)
    entries = []
    for step in range(1, updates + 1):
        selections = []
        for examples in train:
            ids = torch.randint(len(examples["actions"]), (16,), generator=generator, device=device)
            selections.append({key: value[ids] for key, value in examples.items()})
        batch = combine(selections, device)
        applied = adapter(batch["actions"], batch["features"])
        if step == 1:
            torch.testing.assert_close(applied, batch["actions"], rtol=0, atol=0)
        torch.testing.assert_close(applied[..., 8:], batch["actions"][..., 8:], rtol=0, atol=0)
        errors = score(applied, batch)
        penalty = (applied[..., :8] - batch["actions"][..., :8]).square().mean()
        objective = errors["joints"] + 0.75 * errors["gripper"] + 0.03 * penalty
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True))
        if step == 1 and gradient <= 0:
            raise ValueError("Regrasp FiLM received no gradient")
        optimizer.step()
        if step == 1:
            print(json.dumps({"heldout": heldout, "rate": rate, "initial_gradient": gradient}), flush=True)
        if step in CHECKPOINTS or step == updates:
            entry = {"heldout": heldout, "rate": rate, "step": step, "scores": metrics(adapter, validation)}
            if output is not None:
                path = output / f"heldout-{heldout[0]}-{heldout[1]}-lr-{rate:.0e}-step-{step:04d}.pt"
                temporary = path.with_suffix(".tmp")
                checkpoint = {"parent": str(parent), "adapter": adapter.state_dict(), "phase": "action_regrasp",
                              "heldout": heldout, "rate": rate, "step": step, "provenance": provenance}
                if conditioning is not None:
                    checkpoint["conditioning"] = conditioning
                    checkpoint["feature_count"] = feature_count
                torch.save(checkpoint, temporary)
                temporary.replace(path)
                entry["weights"] = str(path)
            print(json.dumps(entry), flush=True)
            entries.append(entry)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    root = directory.parent
    parent = root / "training-sft-dagger-expanded-19000/step-019000.pt"
    established, source_files = windows(root)
    natural, natural_files = natural_windows(root)
    if args.preflight:
        examples = [row for row in established if row[0]["seed"] in (*FOLDS[0], *FOLDS[1])]
        folds = FOLDS[:1]
    else:
        profiles = {row[0]["profile"] for row in natural}
        if len({row[0]["seed"] for row in natural}) < 4 or len(profiles) < 2:
            raise ValueError("Need at least four verified natural regrasp clips across two profiles")
        sorted_natural = sorted(natural, key=lambda row: (row[0]["profile"], row[0]["seed"]))
        first = sorted_natural[0][0]["seed"]
        last = sorted_natural[-1][0]["seed"]
        folds = ((first, 673088), (last, 673052))
        examples = natural + [row for row in established if row[0]["task_id"] == 1]

    formal = root / "heldout-confirmation/manifest.json"
    reserved = {seed for group in load(formal)["tasks"].values()
                for seeds in group["profile_seeds"].values() for seed in seeds}
    if {row[0]["seed"] for row in examples} & reserved:
        raise ValueError("Training input overlaps formal policy confirmation")
    sources = [parent, formal, Path(__file__).resolve(), directory / "train_regrasp_film.py",
               *source_files, *natural_files]
    provenance = {str(path.relative_to(root)): file_digest(path) for path in sources}
    torch.set_num_threads(2)
    device = torch.device("cpu" if args.preflight else "cuda")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    actor, preprocess, _ = prepare(saved["config"], device)
    actor.load_state_dict(saved["model"], strict=True)
    actor.requires_grad_(False).eval()
    del saved
    reader = EpisodeReader(max_open=12)
    stride = 48 if args.preflight else 3
    batches = [(row[0]["task_id"], row[0]["seed"], cache(reader, preprocess, actor, row, device, stride))
               for row in examples]
    output = None if args.preflight else directory / "action-weights"
    if output:
        output.mkdir(exist_ok=False)
    results = []
    for heldout in folds:
        train = [combine([batch for problem, seed, batch in batches if problem == task and seed not in heldout], device)
                 for task in (0, 1)]
        validation = [(task, seed, combine([batch], device)) for task, seed, batch in batches if seed in heldout]
        if {seed for _, seed, _ in validation} != set(heldout):
            raise ValueError("Expected separate held-out tasks and seeds")
        rates = LEARNING_RATES[:1] if args.preflight else LEARNING_RATES
        for rate in rates:
            results.append(train_fold(train, validation, heldout, rate, 1 if args.preflight else CHECKPOINTS[-1],
                                      device, output, parent, provenance))
    if output:
        result = {"experiments": results, "provenance": provenance}
        (output / "summary.tmp").write_text(json.dumps(result, indent=2) + "\n")
        (output / "summary.tmp").replace(output / "summary.json")


if __name__ == "__main__":
    main()
