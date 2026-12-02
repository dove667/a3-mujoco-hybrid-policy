"""Train three preregistered alternatives only after the complete grouped collection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch

from placement_actor import ARCHITECTURE, ACTION_OFFSETS_M, FEATURES
from placement_chooser import PlacementChooser
from train_placement_actor import terminal_reward
from signed_return_optimizer import update
from initialization_audit import compare_initializations
from process_returns import decision_returns, leave_one_out_baselines, step_rewards


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text(path):
    if path.exists():
        return path.read_text()
    with gzip.open(path.with_name(path.name + ".gz"), "rt") as stream:
        return stream.read()


def initial_public_fingerprint(folder):
    first = json.loads((folder / "frames/public-frames.jsonl").read_text().splitlines()[0])
    if first["step"] != 0:
        raise ValueError("Missing original initialization observation")
    image_hashes = {camera: digest(folder / "frames" / image)
                    for camera, image in first["images"].items()}
    public = {key: value for key, value in first.items() if key.startswith("observation.")}
    return hashlib.sha256(json.dumps({"public": public, "images": image_hashes},
                                    sort_keys=True).encode()).hexdigest()


def load_collection(lane, checkpoint):
    plan = json.loads((lane / "plan.json").read_text())
    summary = json.loads((lane / "summary.json").read_text())
    if (summary["status"] != "complete" or summary["native_completed"] != 48
            or summary["received"] != 48 or summary["expected"] != 48
            or len(summary["results"]) != 48):
        raise ValueError("Require the complete preregistered48 episodes")
    status = lane / "status"
    released = lane / "gpu-lease-released.json"
    if (not status.is_file() or status.read_text().strip() != "0"
            or not released.is_file() or not json.loads(released.read_text()).get("released")):
        raise ValueError("Collection process has not closed successfully")
    declared = {row["id"]: row for row in plan["cases"]}
    if len(declared) != 48 or {row["id"] for row in summary["results"]} != set(declared):
        raise ValueError("Collection differs from its declared case set")
    for name in ["source-check-end.log", "model-check-end.log"]:
        value = (lane / name).read_text()
        if not value.strip() or "FAILED" in value:
            raise ValueError("Source/model closure failed or is empty")
    if digest(checkpoint) != plan["initial_checkpoint_sha256"]:
        raise ValueError("Wrong behavior checkpoint")
    configured = json.loads((lane / "configured-models.json").read_text())
    actor = [row for row in configured if row["configuration_key"] == "A3_PLACEMENT_RL_WEIGHTS"]
    if len(actor) != 1 or actor[0]["sha256"] != digest(checkpoint):
        raise ValueError("Configured actor differs from initial actor")
    episodes = []
    group_initials = {}
    group_reference_folders = {}
    for result in summary["results"]:
        case = declared[result["id"]]
        if result["status"] != "complete":
            raise ValueError("Executed failures count; technical errors require diagnosis")
        folder = lane / case["id"]
        native = json.loads((folder / "native-report.json").read_text())
        run = native["run"]
        if (run["policy"] != "placement_process_policy:make_candidate"
                or run["workers"] != 1 or run["episodes"] != 1 or run["max_steps"] != 12000
                or run["protocol"] != "course-v1"
                or run["git_commit"] != "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
                or run["protocol_sources_changed_during_run"]):
            raise ValueError("Native collection protocol changed")
        if len(native["episodes"]) != 1:
            raise ValueError("Wrong native episode quota")
        episode = native["episodes"][0]
        if episode["seed"] != case["seed"]:
            raise ValueError("Native initialization seed differs")
        fingerprint = initial_public_fingerprint(folder)
        group = case["training_group"]
        reference_folder = group_reference_folders.setdefault(group, folder)
        initial_comparison = compare_initializations(reference_folder, folder)
        group_initials[group] = fingerprint
        trace = json.loads(text(folder / "policy-trace.json"))
        decisions = [row for row in trace if row.get("event") == "placement_residual_decision"]
        if (len({row["batch"] for row in decisions}) != len(decisions)
                or any(row.get("selection_mode") != "stochastic_training" for row in decisions)):
            raise ValueError("Expected unique stochastic decisions per packet")
        motors = [json.loads(line) for line in text(folder / "frames/executed-actions.jsonl").splitlines()]
        with gzip.open(folder / "process/process.jsonl.gz", "rt") as stream:
            records = [row for row in map(json.loads, stream) if row["event"] == "step"]
        process_summary = json.loads((folder / "process/summary.json").read_text())
        if (len(motors) != len(records) or len(records) != episode["steps"]
                or records[-1]["target_count"] != episode["score"]):
            raise ValueError("Process/motor/native lengths or final counts differ")
        with gzip.open(folder / "process/process.jsonl.gz", "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != process_summary["uncompressed_sha256"]:
                raise ValueError("Process archive digest differs")
        receipt = json.loads((folder / "receipt.json").read_text())
        for archived in receipt["lossless_trace_archives"]:
            with gzip.open(archived["archive"], "rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != archived["original_sha256"]:
                    raise ValueError("Lossless trace archive differs")
        rewards, reward_audit = step_rewards(records, [row["executed_phase"] for row in motors],
                                            capacity=episode["max_score"], budget=12000,
                                            native_success=episode["success"])
        steps = [row["native_step"] for row in decisions]
        episodes.append({"id": case["id"], "group": group, "group_member": case["group_member"],
                         "initial_fingerprint": fingerprint, "initial_comparison": initial_comparison,
                         "decisions": decisions,
                         "terminal_return": terminal_reward(episode),
                         "process_returns": decision_returns(rewards, steps),
                         "process_episode_return": sum(rewards), "reward_audit": reward_audit,
                         "native_sha256": digest(folder / "native-report.json")})
    for group in group_initials:
        members = [episode["group_member"] for episode in episodes if episode["group"] == group]
        if sorted(members) != [0, 1, 2, 3]:
            raise ValueError("Incomplete or duplicated matched context members")
    return episodes


def training_decisions(episodes):
    baselines = leave_one_out_baselines([row["process_episode_return"] for row in episodes],
                                       [row["group"] for row in episodes])
    data = []
    for episode, baseline in zip(episodes, baselines, strict=True):
        for event, process_return in zip(episode["decisions"], episode["process_returns"], strict=True):
            data.append({**event, "terminal_return": episode["terminal_return"],
                         "process_return": process_return,
                         "group_advantage": episode["process_episode_return"] - baseline})
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior optimizer artifacts")
    torch.set_num_threads(2)
    episodes = load_collection(args.collection, args.checkpoint)
    data = training_decisions(episodes)
    if len(data) < 2:
        raise ValueError("Too few placement decisions")
    features = torch.tensor([row["public_features"] for row in data], dtype=torch.float32)
    actions = torch.tensor([row["residual_action"] for row in data], dtype=torch.long)
    logp = torch.tensor([row["log_probability"] for row in data], dtype=torch.float32)
    values = torch.tensor([row["value"] for row in data], dtype=torch.float32)
    args.output.mkdir(exist_ok=False)
    reports = {}
    for method in ["terminal_PPO", "process_PPO", "process_group_relative_LOO_clipped"]:
        chooser = PlacementChooser(args.checkpoint)
        key = "terminal_return" if method == "terminal_PPO" else "process_return"
        returns = torch.tensor([row[key] for row in data], dtype=torch.float32)
        advantages = (torch.tensor([row["group_advantage"] for row in data], dtype=torch.float32)
                      if method == "process_group_relative_LOO_clipped" else None)
        metrics, optimizer = update(chooser.model, features, actions, logp, values, returns,
                                    advantages=advantages)
        path = args.output / (method + ".pt")
        torch.save({"architecture": ARCHITECTURE, "features": FEATURES,
                    "offsets_m": list(ACTION_OFFSETS_M), "weights": chooser.model.state_dict(),
                    "optimizer": optimizer, "algorithm": method,
                    "behavior_checkpoint_sha256": digest(args.checkpoint)}, path)
        with torch.no_grad():
            chosen = chooser.model(features)[0].argmax(-1)
        reports[method] = {**metrics, "checkpoint_sha256": digest(path),
                           "training_greedy_action_counts": torch.bincount(chosen, minlength=5).tolist()}
    report = {"status": "complete", "scope": "Training only; independent native evaluation required",
              "episodes": len(episodes), "decisions": len(data), "methods": reports,
              "collection_plan_sha256": digest(args.collection / "plan.json")}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "reward-audit.json").write_text(json.dumps(episodes, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["status", "episodes", "decisions"]}), flush=True)


if __name__ == "__main__":
    main()
