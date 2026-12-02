"""Sample complete episode histories and split by global randomization seed."""

import random


def split_seed_groups(cases, validation_count=2):
    seeds = sorted({case["seed"] for case in cases})
    if not 1 <= validation_count < len(seeds):
        raise ValueError("Require disjoint nonempty train/validation seed groups")
    random.Random(20261128).shuffle(seeds)
    validation = set(seeds[:validation_count])
    return {seed: "validation" if seed in validation else "train" for seed in seeds}


def sample_public_frames(frames, limit=32):
    steps = [frame["step"] for frame in frames]
    if limit < 2 or not frames or steps != sorted(set(steps)):
        raise ValueError("Require chronological distinct public frames and limit>=2")
    if len(frames) <= limit:
        return list(frames)
    indices = [i * (len(frames) - 1) // (limit - 1) for i in range(limit)]
    return [frames[i] for i in indices]
