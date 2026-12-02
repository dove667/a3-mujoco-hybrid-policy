"""Fit slot admission on closed cohorts and evaluate separate development snapshots."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from slot_admission_calibration import BASELINE, CANDIDATES, fit, grouped_cv, summarize


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()



def read_initial_events(path):
    """Decode only the bounded event prefix, not the large motor-action tail."""
    with path.open() as stream:
        text = stream.read(2 * 1024**2)
    if not text.lstrip().startswith("["):
        raise ValueError("Expected a trace event array")
    position = text.index("[") + 1
    decoder = json.JSONDecoder()
    found = {}
    while position < len(text):
        while position < len(text) and (text[position].isspace() or text[position] == ","):
            position += 1
        event, position = decoder.raw_decode(text, position)
        name = event.get("event")
        if name in {"unified_visual_initial_plan", "initial_public_target_scene"}:
            found[name] = event
        if len(found) == 2:
            return (found["unified_visual_initial_plan"],
                    found["initial_public_target_scene"]["refined"])
    raise ValueError("Initial public events missing from2MiB prefix")

def collect(lanes, require_closed):
    rows, snapshots, model_hashes = [], [], set()
    for lane in lanes:
        lane = lane.resolve()
        raw = (lane / "summary.json").read_bytes()
        summary = json.loads(raw)
        if require_closed and (
            summary["status"] != "complete" or summary["received"] != 100
            or (lane / "status").read_text().strip() != "0"
            or not json.loads((lane / "gpu-lease-released.json").read_text())["released"]
        ):
            raise ValueError("Calibration requires complete closed cohorts")
        models = json.loads((lane / "configured-models.json").read_text())
        model_hashes.add(next(r["sha256"] for r in models
                              if r["configuration_key"] == "A3_TARGET_SCENE_WEIGHTS"))
        snapshots.append({"lane": str(lane), "received": summary["received"],
                          "summary_sha256": hashlib.sha256(raw).hexdigest()})
        for receipt in summary["results"]:
            if (receipt["status"] != "complete" or receipt.get("returncode") != 0
                    or receipt["task"] == "two-boxes"):
                continue
            folder = lane / receipt["id"]
            native_path, trace_path = folder / "native-report.json", folder / "policy-trace.json"
            native = json.loads(native_path.read_text())["episodes"][0]
            initial, scene = read_initial_events(trace_path)
            actual_capacity = 20 if receipt["task"].startswith("2x10") else 10
            metadata = native["randomization"].get("scenario") or {}
            counts = metadata.get("initial_target_counts", [0])
            ids = metadata.get("prefilled_slot_ids", [])
            if len(counts) != 1 or len(ids) != counts[0]:
                raise ValueError("Need explicit single-box occupied-slot labels")
            if any(type(i) is not int or not 0 <= i < actual_capacity for i in ids):
                raise ValueError("Offline slot label outside physical capacity")
            labels = np.zeros(actual_capacity, np.int8)
            labels[ids] = 1
            if native["max_score"] + int(labels.sum()) != actual_capacity:
                raise ValueError("Offline new-cookie quota disagrees with physical labels")
            target = scene["instances"][0] if scene["instances"] else {}
            rows.append({
                "id": str(folder), "seed": native["seed"],
                "public": {"capacity": initial["capacity"],
                           "instance_count": scene["instance_count"],
                           "count_probability": scene["count_probability"],
                           "desired_count_prediction": target.get("desired_count_prediction"),
                           "desired_count_probability": target.get("desired_count_probability", 0),
                           "slot_probabilities": target.get("occupied_slot_probabilities", [])},
                "labels_offline": {"capacity": actual_capacity, "occupied": labels.tolist()},
                "sources": {str(native_path): digest(native_path), str(trace_path): digest(trace_path)},
            })
    if len(model_hashes) != 1:
        raise ValueError("Scene-predictor checkpoint changed across cohorts")
    return rows, snapshots, next(iter(model_hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--development", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    training, training_sources, checkpoint = collect(args.train, True)
    development, development_sources, validation_checkpoint = collect(args.development, False)
    if checkpoint != validation_checkpoint:
        raise ValueError("Training and development predictors differ")
    if {r["seed"] for r in training} & {r["seed"] for r in development}:
        raise ValueError("A seed crosses calibration and development data")
    selected, trials = fit(training)
    folds = grouped_cv(training)
    baseline = summarize(development, BASELINE)
    candidate = summarize(development, selected)
    eligible = (
        selected is not None and all(f["selected_rule"] is not None for f in folds)
        and sum(f["candidate"]["wrong_admissions"] for f in folds) == 0
        and candidate["wrong_admissions"] == 0
        and candidate["correct_nonempty"] > baseline["correct_nonempty"])
    args.output.mkdir()
    for name, rows in [("training", training), ("development", development)]:
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    result = {
        "scope": "Offline public-score calibration only;development worlds were already inspected,not independent holdout",
        "training_sources": training_sources, "development_sources": development_sources,
        "training_cases": len(training), "development_cases": len(development),
        "scene_checkpoint_sha256": checkpoint, "candidate_grid": CANDIDATES,
        "selected_rule": selected, "training_trials": trials,
        "training_baseline": summarize(training, BASELINE),
        "training_candidate": summarize(training, selected),
        "seed_grouped_cv": folds, "development_baseline": baseline,
        "development_candidate": candidate, "eligible_for_native_trial": eligible,
        "actor_changed": False, "native_samples_added": 0,
        "runner_sha256": digest(Path(__file__)),
        "calibrator_sha256": digest(Path(__file__).with_name("slot_admission_calibration.py")),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if selected is not None:
        (args.output / "model.json").write_text(json.dumps({
            "input_contract": "public_target_scene20_and_public_capacity",
            **selected, "integrated": False}, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in [
        "training_cases", "development_cases", "selected_rule", "training_baseline",
        "training_candidate", "development_baseline", "development_candidate",
        "eligible_for_native_trial"]}))


if __name__ == "__main__":
    main()
