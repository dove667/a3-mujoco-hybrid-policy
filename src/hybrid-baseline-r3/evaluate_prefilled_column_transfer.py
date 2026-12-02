"""Fill one visually identified empty column with the shared 2×5 transfer controller."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from v10_leaves_17e0363838a9.two5_inner.perception import VisionEstimator
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator as SourceVision

from audit_available_source_columns import read_source_groups
from camera_observation import OnDemandCameraPolicy
from evaluate_two5_source_column_guard import GuardedSourceColumn
from train_prefilled_target_rgb import batch_tensor, make_model


class PrefilledTransfer:
    action_mode = "cartesian_delta"

    def __init__(self, config, weights):
        self.config = config
        self.model = None
        if weights is not None:
            self.model = make_model()
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.model.eval()

    def reset(self, context):
        self.context = context
        self.transfer = None
        self.rejected = False
        self.selection = {}

    @property
    def finished(self):
        return self.rejected or (self.transfer is not None and self.transfer.finished)

    def occupied_column(self, observation):
        if self.model is not None:
            return self.learned_occupied_column(observation)
        return self.geometry_occupied_column(observation)

    def learned_occupied_column(self, observation):
        with torch.inference_mode():
            probabilities = self.model(batch_tensor([observation["observation.images.front"]]))[0].softmax(0)
        column = int(probabilities.argmax())
        self.selection["p_empty_left_right"] = probabilities.tolist()
        return column if column and probabilities[column] >= 0.8 else None

    def geometry_occupied_column(self, observation):
        vision = VisionEstimator(self.config)
        scene = vision.estimate(observation, {"stage": "VERIFY", "count": 5})
        occupancy = scene["target_occupancy"]
        self.selection["measured_target_occupancy"] = occupancy
        occupied = [int(column) + 1 for column, reading in occupancy.items() if reading["bounds"] is not None]
        if set(occupancy) == {"0", "1"} and len(occupied) == 1:
            return occupied[0]
        return None

    def initialize_transfer(self, observation):
        occupied = self.occupied_column(observation)
        self.selection["occupied_column"] = occupied
        if occupied is None:
            return False

        vision = SourceVision(self.config)
        vision.reset(self.context)
        groups = read_source_groups(vision, observation)
        candidates = [row for row in groups if row["column"] in (2, 3) and row["start"] == 0
                      and row["state"] == "present" and row["count_interval"] == [5, 5]]
        self.selection["source_groups"] = [
            {key: row[key] for key in ("column", "start", "state", "confidence", "count_interval")}
            for row in groups
        ]
        if not candidates:
            return False
        source = max(candidates, key=lambda row: row["confidence"])["column"]
        target = 3 - occupied
        self.selection.update(source_column=source, empty_target_column=target)
        self.transfer_task = f"Transfer 10 cookies from source column {source} into the 2x5 target box."
        self.transfer = GuardedSourceColumn(replace(self.context, task=self.transfer_task))
        controller = self.transfer.policy.active.controller
        selected_batch = target - 1
        first_indices = controller.batch_ledger[0]["planned_indices"].copy()
        controller.batch_sizes = [5 if batch == selected_batch else 0 for batch in range(2)]
        for batch, ledger in enumerate(controller.batch_ledger):
            planned = batch == selected_batch
            ledger.update(planned_count=5 if planned else 0, planned_indices=first_indices if planned else [],
                          state="planned" if planned else "skipped")
        controller._skip_zero_batches()
        controller._stage_batch = controller.batch_index
        return True

    def act(self, observation, task=""):
        if self.transfer is None:
            self.rejected = not self.initialize_transfer(observation)
            print(json.dumps(self.selection), flush=True)
            if self.rejected:
                action = np.zeros(14, dtype=np.float32)
                action[[6, 13]] = 2 * observation["observation.state"][[7, 15]] - 1
                return action
        return self.transfer.act(observation, self.transfer_task)

    def close(self):
        if self.transfer is not None:
            self.transfer.policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("basic", "medium", "advanced"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    runner = make_cookie_benchmark("prefilled", profile=args.profile, max_steps=500)
    policy = PrefilledTransfer(runner.config, args.weights)
    env = runner.create_env(render_cameras=False)
    observed = OnDemandCameraPolicy(policy, env)
    try:
        result = runner.run_episode(observed, args.seed, env=env)
    finally:
        policy.close()
        env.close()
    if policy.rejected and result.steps != 1:
        raise RuntimeError("An unidentified destination must end after the initial observation")
    with args.output.open("x") as output:
        json.dump({
            "selector": "learned" if args.weights else "geometry",
            "selection": policy.selection,
            "native_report": asdict(result),
            "trace": [] if policy.transfer is None else policy.transfer.trace,
        }, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
