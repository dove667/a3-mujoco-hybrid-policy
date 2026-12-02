"""Measure whether RGB source-presence estimates can distinguish occupied columns."""

import argparse
import json
from pathlib import Path

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from camera_observation import OnDemandCameraPolicy
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class SourcePresenceSweep:
    action_mode = "joint_position"

    def __init__(self, starts=(0, 5)):
        self.starts = starts

    def reset(self, context):
        self.vision = VisionEstimator(load_config(resource_root() / "configs/cookie_batch.yaml"))
        self.vision.reset(context)
        self.finished = False
        self.readings = []

    def act(self, observation, task=""):
        self.readings = read_source_groups(self.vision, observation, self.starts)
        self.finished = True
        return observation["observation.state"].copy()


def read_source_groups(vision, observation, starts=(0, 5)):
    readings = []
    for column in range(1, 5):
        first_index = 20 * (column - 1)
        for start in starts:
            indices = list(range(first_index + start, first_index + start + 5))
            scene = vision.estimate(observation, {
                "stage": "SELECT", "batch_index": len(readings), "source_column": column,
                "source_start_index": start, "count": 5, "requested_indices": indices,
                "planned_indices": indices, "target_column": 0,
            })
            presence = scene["source_presence"]
            if presence.get("object_scope") != indices:
                raise ValueError("Source estimate did not concern the requested cookie group")
            readings.append({
                "column": column, "start": start, "indices": indices,
                "state": presence["state"], "confidence": presence["confidence"],
                "count_interval": presence.get("count_interval", [0, 5]),
                "views": presence.get("per_camera", []),
            })
    return readings


class SourceLabels:
    source_mask = None

    def add_frame(self, observation, action, info, **kwargs):
        self.source_mask = info["cookies_in_source_mask"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("2x5", "missing-columns", "partial-gaps", "cross-column"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("basic", "medium", "advanced"), default="medium")
    parser.add_argument("--all-windows", action="store_true")
    args = parser.parse_args()
    runner = make_cookie_benchmark(args.case, profile=args.profile, prompt_style="task", max_steps=500)
    actor = SourcePresenceSweep(range(16) if args.all_windows else (0, 5))
    labels = SourceLabels()
    env = runner.create_env(render_cameras=False)
    try:
        result = runner.run_episode(OnDemandCameraPolicy(actor, env), args.seed, env=env, diagnostic=labels)
    finally:
        env.close()
    if result.steps != 1 or labels.source_mask is None or len(actor.readings) != 4 * len(actor.starts):
        raise ValueError("Source sweep did not complete on the first observation")
    for reading in actor.readings:
        reading["measured_native_count"] = sum(bool(labels.source_mask[i]) for i in reading["indices"])
    with args.output.open("x") as output:
        json.dump({"task": args.case, "profile": args.profile, "seed": args.seed, "readings": actor.readings}, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
