"""Read the frozen A3 training split by source episode."""

import collections
import hashlib
import json
from pathlib import Path

CAM = ("observation.images.front", "observation.images.left_wrist",
       "observation.images.right_wrist")
KEYS = ("observation.state", "action", "action_is_pad", *CAM)
CHUNK = 50
FPS = 20

SPLIT_TRAIN_SHA = "b6b29eb89352db56ea6c72799c4ed1f4b9f4dfedb34fea90b47fc2025a902771"
SPLIT_VAL_SHA = "fba92bc0ac88b07edbb464dc6ed023f3fe283c4404124ffb8eb1bf8a79e11ed0"


def items_of(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    if isinstance(d, list):
        return d
    for k in ("episodes", "items", "entries", "train", "val"):
        if isinstance(d.get(k), list):
            return d[k]
    raise ValueError("no list in " + str(path))


def build_manifest(split_dir: Path, out_path: Path) -> tuple[Path, dict]:
    """Rebuild manifest v1 from the frozen split; verify hashes, dedup, zero train/val overlap."""
    train_p, val_p = split_dir / "split-train.json", split_dir / "split-val.json"
    if digest(train_p) != SPLIT_TRAIN_SHA:
        raise ValueError("split-train hash changed: " + digest(train_p))
    if digest(val_p) != SPLIT_VAL_SHA:
        raise ValueError("split-val hash changed: " + digest(val_p))
    train, val = items_of(train_p), items_of(val_p)

    def key(it):
        return (str(Path(it["root"]).resolve()), int(it["episode_index"]))

    tr_k, va_k = [key(i) for i in train], [key(i) for i in val]
    if len(set(tr_k)) != len(tr_k) or len(set(va_k)) != len(va_k):
        raise ValueError("duplicate (root, episode_index) inside a split")
    if len({(i["task"], i["seed"]) for i in train}) != len(train):
        raise ValueError("duplicate (task, seed) in train")
    overlap = set(tr_k) & set(va_k)
    if overlap:
        raise ValueError("train/val overlap: %d" % len(overlap))

    pins: dict[str, list] = {}
    rows = []
    for it in train:
        root = str(Path(it["root"]).resolve())
        if root not in pins:
            info = Path(root) / "meta" / "info.json"
            if not info.is_file():
                raise ValueError("no meta/info.json in " + root)
            pins[root] = [(str(info), digest(info))]
        rows.append({"task": it["task"], "seed": int(it["seed"]), "root": root,
                     "episode_index": int(it["episode_index"]), "frames": int(it["frames"]),
                     "job_id": "split-b6b29eb8", "admitted": True,
                     "files": [{"path": p, "sha256": h} for p, h in pins[root]]})
    counts = collections.Counter(r["task"] for r in rows)
    if counts["2x5"] != 900 or counts["2x10"] != 900:
        raise ValueError("split manifest is not 900+900: %s" % dict(counts))
    out_path.write_text(json.dumps({"schema": 1, "source_split_sha256": SPLIT_TRAIN_SHA,
                                    "episodes": rows}, indent=1), encoding="utf-8")
    info = {"split_train_sha256": SPLIT_TRAIN_SHA, "split_val_sha256": SPLIT_VAL_SHA,
            "split_train_n": len(train), "split_val_n": len(val),
            "train_val_overlap": 0, "dup_root_episode_index": 0,
            "counts": dict(counts), "roots": len(pins),
            "frames": {t: sum(r["frames"] for r in rows if r["task"] == t)
                       for t in ("2x5", "2x10")}}
    info["frame_ratio_2x5_over_2x10"] = round(
        info["frames"]["2x5"] / max(1, info["frames"]["2x10"]), 4)
    return out_path, info


def digest(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---------------------------------------------------------------- manifest (fb-0003)
def manifest_load(path: str, expect: dict[str, int]) -> tuple[list[dict], dict]:
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != 1 or not isinstance(doc.get("episodes"), list):
        raise ValueError("invalid manifest schema")
    rows = doc["episodes"]
    seen_seed, seen_ep, checked = set(), set(), {}
    for r in rows:
        if r.get("admitted") is not True or r.get("task") not in ("2x5", "2x10") or not r.get("job_id"):
            raise ValueError("unadmitted episode or missing source")
        seed_key = (r["task"], r["seed"])
        src_key = (str(Path(r["root"]).resolve()), int(r["episode_index"]))
        if seed_key in seen_seed or src_key in seen_ep:
            raise ValueError("duplicate episode or task/seed")
        seen_seed.add(seed_key)
        seen_ep.add(src_key)
        if int(r["frames"]) < 3 or not r.get("files"):
            raise ValueError("missing frames or asset hashes")
        for f in r["files"]:
            name, expected = f["path"], f["sha256"]
            if name in checked and checked[name] != expected:
                raise ValueError("inconsistent file pins: " + name)
            if name not in checked:
                if digest(name) != expected:
                    raise ValueError("asset hash mismatch: " + name)
                checked[name] = expected
    counts = collections.Counter(r["task"] for r in rows)
    # fixed training split from the 1800/200 files -- 900+900, not the old 1000 floor
    if dict(counts) != expect:
        raise ValueError("manifest task counts %s != expected %s" % (dict(counts), expect))
    return rows, dict(counts)


class EpisodeReader:
    """Read one episode of one source root; verifies frames/episode/frame/chunk shape."""

    def __init__(self, max_open: int = 8):
        self.cache = collections.OrderedDict()
        self.max_open = max_open

    def get(self, row, frame):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        key = (row["root"], int(row["episode_index"]))
        if key not in self.cache:
            ds = LeRobotDataset("a3/dagger", root=key[0], episodes=[key[1]],
                                download_videos=False, video_backend="pyav",
                                delta_timestamps={"action": [i / FPS for i in range(CHUNK)]})
            if len(ds) != row["frames"]:
                raise ValueError("manifest frames %d != dataset %d for %s ep %d"
                                 % (row["frames"], len(ds), key[0], key[1]))
            self.cache[key] = ds
            if len(self.cache) > self.max_open:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        s = self.cache[key][frame]
        if int(s["episode_index"]) != key[1] or int(s["frame_index"]) != frame:
            raise ValueError("wrong dataset episode/frame")
        if tuple(s["action"].shape) != (CHUNK, 16) or s["action_is_pad"].shape != (CHUNK,):
            raise ValueError("wrong action chunk shape %s" % (tuple(s["action"].shape),))
        return s


