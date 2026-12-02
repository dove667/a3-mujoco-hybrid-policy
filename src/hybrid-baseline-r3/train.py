"""Train the A3 policy from random initialization with a frozen episode split."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from episode_data import KEYS, EpisodeReader, build_manifest, items_of, manifest_load
from model import A3Policy


class EpisodeBatches(IterableDataset):
    def __init__(self, rows, batch_size, seed):
        self.by_task = {task: [row for row in rows if row["task"] == task]
                        for task in ("2x5", "2x10")}
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        rng = random.Random(self.seed + (worker.id if worker else 0))
        reader = EpisodeReader()
        while True:
            samples, ids = [], []
            # Keep each rank's batch balanced and reuse an episode across a few frames.
            for index, rows in enumerate(self.by_task.values()):
                row = rng.choice(rows)
                for _ in range(self.batch_size // 2):
                    samples.append(reader.get(row, rng.randrange(row["frames"])))
                    ids.append(index)
            yield {key: torch.stack([sample[key] for sample in samples]) for key in KEYS}, torch.tensor(ids)


def prepare(config, device):
    policy_config = PreTrainedConfig.from_pretrained(config["processor_source"], local_files_only=True)
    policy_config.device = str(device)
    policy_config.pretrained_backbone_weights = None
    policy_config.pretrained_path = None
    policy_config.n_decoder_layers = config["decoder_layers"]
    policy_config.n_action_steps = config["n_action_steps"]
    model = A3Policy(policy_config, config["experts"], config["top_k"]).to(device)
    pre, post = make_pre_post_processors(
        policy_config, pretrained_path=config["processor_source"],
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return model, pre, post


def validation(model, preprocess, frozen_batches, device):
    model.eval()
    errors, counts = torch.zeros(2, device=device), torch.zeros(2, device=device)
    with torch.no_grad():
        for raw, ids in frozen_batches:
            batch = preprocess(raw)
            model.set_task(ids.to(device))
            prediction = model.predict_action_chunk(batch)
            valid = ~batch["action_is_pad"]
            per_frame = (prediction - batch["action"]).abs().mean(-1)
            by_sample = (per_frame * valid).sum(1)
            errors.index_add_(0, ids.to(device), by_sample)
            counts.index_add_(0, ids.to(device), valid.sum(1).float())
    if dist.is_initialized():
        dist.all_reduce(errors)
        dist.all_reduce(counts)
    model.train()
    return dict(zip(("2x5", "2x10"), (errors / counts).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = Path(config["output"])
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu" if args.preflight else f"cuda:{local}")
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(config["seed"])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if not rank:
        _, info = build_manifest(Path(config["split_dir"]), manifest)
        print(json.dumps({"event": "manifest", **info}), flush=True)
    if world > 1:
        dist.barrier()
    rows, _ = manifest_load(str(manifest), {"2x5": 900, "2x10": 900})
    model, preprocess, postprocess = prepare(config, device)
    if not rank:
        print(json.dumps({"event": "initialized", "params": sum(p.numel() for p in model.parameters()),
                          "world_size": world, "initialization": "random"}), flush=True)
        model.config.save_pretrained(out)
        preprocess.save_pretrained(out)
        postprocess.save_pretrained(out)

    training_data = EpisodeBatches(rows, config["batch_per_gpu"], config["seed"] + 1000 * rank)
    if args.preflight:
        raw, ids = next(iter(training_data))
        loss, details = model(preprocess(raw), ids)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.task_embedding.weight.grad).all()
        print(json.dumps({"event": "preflight", "loss": loss.item(), **details}), flush=True)
        return

    val = items_of(Path(config["split_dir"]) / "split-val.json")
    val_data = iter(EpisodeBatches(val, config["batch_per_gpu"], config["seed"] + 50000 + 1000 * rank))
    frozen_batches = [next(val_data) for _ in range(config["validation_batches_per_gpu"])]
    loader = DataLoader(training_data, batch_size=None, num_workers=config["workers_per_gpu"],
                        multiprocessing_context="spawn", pin_memory=True)
    model.train()
    train_model = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True) \
        if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], fused=True)
    training_batches = iter(loader)
    start = time.monotonic()
    for step in range(1, config["updates"] + 1):
        raw, ids = next(training_batches)
        batch = preprocess(raw)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = train_model(batch, ids.to(device, non_blocking=True))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not rank and (step == 1 or step % 20 == 0):
            print(json.dumps({"event": "train", "step": step, "loss": loss.item(),
                              "grad_norm": norm.item(), "seconds": time.monotonic() - start,
                              "peak_gib": torch.cuda.max_memory_allocated() / 2**30, **metrics}), flush=True)
        if step == 1 or step % config["checkpoint_every"] == 0 or step == config["updates"]:
            val_metrics = validation(model, preprocess, frozen_batches, device)
            if not rank:
                output = out / f"step-{step:06d}.pt"
                temp = output.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step, "config": config, "validation_l1": val_metrics}, temp)
                temp.replace(output)
                print(json.dumps({"event": "checkpoint", "step": step, "path": str(output),
                                  "validation_l1": val_metrics}), flush=True)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
