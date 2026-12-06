"""Persist public policy diagnostics at process exit for official one-episode jobs."""

import atexit
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2

from recorded_handoff_search import RecordedHandoffSearch


def json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


class DiagnosticBaseline(RecordedHandoffSearch):
    """Keep the latest public observation without altering selected actions."""

    def act(self, observation, task=''):
        self.last_public_images = {
            camera: observation[f'observation.images.{camera}'].copy()
            for camera in ('front', 'left_wrist', 'right_wrist')
        }
        return super().act(observation, task)


def make_baseline():
    policy = DiagnosticBaseline(os.environ['A3_ACT_CHECKPOINT'], 'cpu')
    output = Path(os.environ['A3_PUBLIC_FRAME_DIR']).parent
    source_root = Path(__file__).resolve().parents[1]

    def save_diagnostics():
        (output / 'policy-trace.json').write_text(
            json.dumps(policy.trace, default=json_default) + '\n'
        )
        for camera, rgb in getattr(policy, 'last_public_images', {}).items():
            if not cv2.imwrite(str(output / f'last-{camera}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f'Failed to write final public frame: {camera}')
        modules = []
        unavailable = []
        for name, module in sorted(sys.modules.copy().items()):
            location = getattr(module, '__file__', None)
            if location is None:
                continue
            path = Path(location).resolve()
            if path.suffix == '.py' and path.is_relative_to(source_root):
                if not path.is_file():
                    unavailable.append({'module': name, 'declared_path': str(path), 'reason': 'synthetic or unavailable source origin'})
                    continue
                modules.append({'module': name, 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (output / 'runtime-source-manifest.json').write_text(json.dumps({'files': modules, 'unavailable_origins': unavailable}, indent=2) + '\n')

    atexit.register(save_diagnostics)
    return policy
