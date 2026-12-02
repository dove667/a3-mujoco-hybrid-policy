"""Calibrate public slot decisions with seed-grouped, offline-only supervision."""

import numpy as np

BASELINE = {"present": .95, "empty": .05}
CANDIDATES = [
    {"present": present, "empty": empty}
    for present in [.6, .7, .8, .85, .9, .95]
    for empty in [.05, .1, .2, .3, .4, .5, .6, .7]
    if empty < present
]


def decode(public, rule):
    """Return known slot states or abstain; never inspect labels or case metadata."""
    if rule is None:
        return None
    present, empty = rule["present"], rule["empty"]
    if not 0 <= empty < present <= 1:
        raise ValueError("Require ordered finite slot thresholds")
    capacity = public["capacity"]
    if (capacity not in (10, 20) or public["instance_count"] != 1
            or not public["count_probability"] >= .95
            or public["desired_count_prediction"] != capacity
            or not public["desired_count_probability"] >= .95):
        return None
    probabilities = np.asarray(public["slot_probabilities"], dtype=float)
    if (probabilities.shape != (20,) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        return None
    scores = probabilities[:capacity]
    if np.any((scores > empty) & (scores < present)):
        return None
    return (scores >= present).astype(np.int8)


def summarize(rows, rule):
    result = {"cases": len(rows), "admitted": 0, "abstained": 0,
              "correct_nonempty": 0, "correct_empty": 0, "wrong_admissions": 0,
              "unsafe_empty_certifications": 0, "missed_occupied_slots": 0}
    for row in rows:
        predicted = decode(row["public"], rule)
        if predicted is None:
            result["abstained"] += 1
            continue
        result["admitted"] += 1
        labels = row["labels_offline"]
        truth = np.asarray(labels["occupied"], dtype=np.int8)
        correct = (len(predicted) == labels["capacity"]
                   and np.array_equal(predicted, truth))
        if correct:
            result["correct_nonempty" if truth.any() else "correct_empty"] += 1
        else:
            result["wrong_admissions"] += 1
            if not predicted.any() and truth.any():
                result["unsafe_empty_certifications"] += 1
        if predicted.shape == truth.shape:
            result["missed_occupied_slots"] += int(((predicted == 0) & (truth == 1)).sum())
    return result


def fit(rows):
    trials = [{**rule, **summarize(rows, rule)} for rule in CANDIDATES]
    safe = [trial for trial in trials if trial["wrong_admissions"] == 0]
    if not safe:
        return None, trials
    selected = max(safe, key=lambda trial: (
        trial["correct_nonempty"], trial["correct_empty"],
        trial["present"] - trial["empty"], -trial["empty"], trial["present"]))
    return {k: selected[k] for k in ["present", "empty"]}, trials


def grouped_cv(rows):
    folds = []
    for seed in sorted({row["seed"] for row in rows}):
        train = [row for row in rows if row["seed"] != seed]
        heldout = [row for row in rows if row["seed"] == seed]
        if not train:
            raise ValueError("Require at least two seed groups")
        rule, _ = fit(train)
        folds.append({
            "heldout_seed": seed, "training_seeds": sorted({r["seed"] for r in train}),
            "heldout_cases": len(heldout), "selected_rule": rule,
            "baseline": summarize(heldout, BASELINE),
            "candidate": summarize(heldout, rule),
        })
    return folds
