"""Freeze a controlled visual-encoder ablation without using new evaluation images."""

import json
from collections import Counter
from pathlib import Path

from native_case_closure import digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    output = ROOT / "experiments/2026-11-29-dynamic-progress-encoder4-r1"
    if output.exists():
        raise FileExistsError(output)
    preflight = ROOT / "experiments/2026-11-29-dynamic-progress-preflight-r1/result.json"
    if json.loads(preflight.read_text())["status"] != "passed":
        raise ValueError("Actual warm-start/decoding preflight required")
    parent = ROOT / "experiments/2026-11-28-progress-count-full100-r1"
    corpus = json.loads((parent / "corpus.json").read_text())
    exclusions = set()
    for relative in ["2026-11-29-joint-full100-paired-r1", "2026-11-29-target-instance-fresh16-r1"]:
        exclusions.update(json.loads((ROOT / "experiments" / relative / "plan.json").read_text())["seeds"])
    by_seed, coverage = {}, {}
    for row in corpus["rows"]:
        metadata = row["metadata"]
        by_seed.setdefault(metadata["seed"], set()).add(metadata["split"])
        histogram = coverage.setdefault(metadata["split"], Counter())
        for count, present in zip(row["offline_labels"]["contained"], row["offline_labels"]["present"], strict=True):
            if present:
                histogram[int(count)] += 1
    if any(len(value) != 1 for value in by_seed.values()) or set(by_seed) & exclusions:
        raise ValueError("Training/validation overlap or new evaluation leakage")
    output.mkdir()
    plan = {
        "scope": "Controlled visual-representation ablation on existing development data;not sufficient to validate rare six-cookie progress or deploy feedback",
        "corpus": str(parent / "corpus.json"), "features": str(parent / "features.pt"),
        "initial_head": str(parent / "selected.pt"),
        "modes": ["frozen", "unfrozen"], "learning_rates": [.001, .0003],
        "encoder_learning_rate_ratio": .1, "steps": 2000, "batch_size": 128,
        "evaluation_interval": 200, "seed": 2026112905,
        "loss": "Same present-target CE+CDF as parent",
        "sampling": "Same inverse training total-count histogram;matched RNG across arms",
        "selection": "Validation NLL across all four arms,report best per mode;no automatic actor integration",
        "cardinality": "Original frozen RGB cardinality output,identical across arms",
        "normalization": "Parent train-only feature statistics retained;no refit on validation",
        "excluded_new_evaluation_seeds": sorted(exclusions),
        "count_coverage": {key: dict(sorted(value.items())) for key, value in coverage.items()},
        "rare_count_limit": "Only one training target withcount6 andzero validationcount6. Representation trial cannot establish six-cookie accuracy;collect balanced dynamic partial layouts before count-based replanning.",
        "output_policy": "Four best checkpoints only;selected hardlink;no optimizer or continuation checkpoints",
        "minimum_free_gib": 20, "gpu_memory_mb": 8192,
        "actor_integrated": False, "adopted": False,
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    source = Path(__file__).parent
    script = f'''#!/usr/bin/env bash
set -euo pipefail
lane={output}
py=/data1/zsh/a3_dual_arm_sim/.venv/bin/python
trap 'printf "%s\\n" "$?" > "$lane/status"' EXIT
export CUDA_VISIBLE_DEVICES="${{A3_EVAL_GPU_UUID:?Allocated GPU required}}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd {ROOT}
source execution/analysis-environment.bash experiments/2026-11-29-joint-full100-candidate-r1/run.sh
test "$(df -Pk /data1 | awk 'NR==2 {{print $4}}')" -ge 20971520
sha256sum -c "$lane/inputs.sha256" > "$lane/source-check-start.log"
"$py" -m pytest -q {ROOT}/checks/test_dynamic_progress_model.py > "$lane/policy-unit-check.log" 2>&1
"$py" -u {source}/train_dynamic_progress.py "$lane" > "$lane/training.log" 2>&1
sha256sum -c "$lane/inputs.sha256" > "$lane/source-check-end.log"
sha256sum -c "$lane/models.sha256" > "$lane/model-check-end.log"
'''
    (output / "run.sh").write_text(script)
    warm = parent / "selected.pt"
    models = [warm, Path(corpus["encoder_path"])]
    (output / "models.sha256").write_text("".join(digest(path) + "  " + str(path) + "\n" for path in models))
    paths = {Path(row.split("  ", 1)[1]) for row in (parent / "inputs.sha256").read_text().splitlines()}
    paths.update(source.glob("*.py"))
    paths.update([warm, output / "plan.json", output / "run.sh",
                  ROOT / "checks/test_dynamic_progress_model.py",
                  ROOT / "checks/preflight_dynamic_progress.py", preflight])
    (output / "inputs.sha256").write_text("".join(digest(path) + "  " + str(path) + "\n" for path in sorted(paths)))
    print(json.dumps({"prepared": str(output), "arms": 4, "rare_count_limit": plan["rare_count_limit"]}))


if __name__ == "__main__":
    main()
