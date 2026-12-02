"""Add public source-view evidence to the paired baseline and candidate receipts."""

import atexit
import json
import os
from pathlib import Path

from course_runtime import json_default
from course_runtime import make_baseline as original_baseline
from source_window_candidate import make_candidate as source_candidate


def record_views(policy):
    def save():
        active = getattr(policy.inner, 'active', None)
        view = getattr(active, 'view', None)
        evidence = getattr(view, 'modified_views', {})
        output = Path(os.environ['A3_PUBLIC_FRAME_DIR']).parent
        (output / 'public-source-views.json').write_text(
            json.dumps(evidence, default=json_default) + '\n'
        )
    atexit.register(save)
    return policy


def make_baseline():
    return record_views(original_baseline())


def make_candidate():
    return record_views(source_candidate())
