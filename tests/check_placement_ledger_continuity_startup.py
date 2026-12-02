"""Compare the ledger-continuity candidate with the integrated control on archived public startup frames."""

import argparse
import atexit
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch

import course_runtime
import numpy as np
import torch
from a3_dual_arm_sim.contracts import EpisodeContext

from public_controller_readout import policy_controller
from screen_sparse_source_endbands import observation
from placement_ledger_continuity_policy import make_candidate
from frozen_integrated_fill_policy_r3 import make_candidate as make_control


def startup(factory, public, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    os.environ["A3_PUBLIC_FRAME_DIR"] = str(directory)
    context = EpisodeContext(seed=0, task="Fill in the box", action_mode="cartesian_delta")
    with redirect_stdout(sys.stderr):
        with patch.object(course_runtime, "atexit", SimpleNamespace(register=lambda _: None)):
            actor = factory()
        try:
            actor.reset(context)
            first = np.asarray(actor.act(public)).copy()
            if first.shape != (14,) or not np.isfinite(first).all():
                raise ValueError("Invalid first motor command")
            controller = policy_controller(actor)
            hooked = bool(controller is not None and getattr(
                controller, "_ledger_continuity_installed", False))
            occupancy = any(row.get("event") == "initial_rgb_source_occupancy"
                            for row in actor.events)
            actor.reset(context)
        finally:
            actor.close()
    return {"first_action": first.tolist(), "reset_ok": True,
            "escape_hook_installed": hooked, "public_occupancy_event": occupancy}


def compare(label, source, scratch):
    trace = source / "policy-trace.json"
    events = json.loads(trace.read_text())
    images = next(row["images"] for row in events
                  if row.get("event") == "initial_public_rgb_lossless")
    with (source / "frames/public-frames.jsonl").open() as stream:
        frame = json.loads(next(stream))
    if frame["step"] != 0:
        raise ValueError("Missing startup frame")
    public, hashes = observation(source, frame, images)
    public.update({"time": 0.0, "observation.velocity": np.zeros(16), "safety_stop": False})
    control = startup(make_control, public, scratch / label / "control")
    candidate = startup(make_candidate, public, scratch / label / "candidate")
    if candidate["first_action"] != control["first_action"]:
        raise ValueError("First motor command changed: " + label)
    if not candidate["public_occupancy_event"]:
        raise ValueError("Missing public occupancy event: " + label)
    return {"source": str(source), "rgb_sha256": hashes,
            "first_action_identical": True, "reset_ok": True,
            "escape_hook_installed": candidate["escape_hook_installed"],
            "public_occupancy_event": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--sparse", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    scratch = Path(mkdtemp(prefix="a3-descend-escape-startup-"))
    atexit.register(shutil.rmtree, scratch)
    results = {label: compare(label, getattr(args, label), scratch)
               for label in ("standard", "sparse")}
    if not results["sparse"]["escape_hook_installed"]:
        raise ValueError("Escape hook did not install on the sparse startup")
    with args.output.open("x") as stream:
        json.dump({"scope": "Public startup, reset and hook installation only",
                   "cases": results}, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v["escape_hook_installed"] for k, v in results.items()}))


if __name__ == "__main__":
    main()
