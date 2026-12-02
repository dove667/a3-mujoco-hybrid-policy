"""Record public near-field decisions without changing the confidence policy."""

import os
from pathlib import Path

from confidence_source_policy_r2 import make_candidate as make_parent
from source_scene_probe import SourceSceneProbe


def make_candidate():
    output = (
        Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent / "public-control-scenes.jsonl"
    )
    return SourceSceneProbe(make_parent(), output, limit=450)
