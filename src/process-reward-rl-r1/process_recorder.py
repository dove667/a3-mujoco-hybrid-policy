"""Record native rewards after env.step without changing actor observations."""
import gzip
import hashlib
import json
from pathlib import Path


class ProcessRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.stream = gzip.open(self.directory / 'process.jsonl.gz', 'xt', compresslevel=3)
        self.steps = 0
        self.last_count = None
        self.peak_count = 0
        self.closed = False

    def write(self, record):
        self.stream.write(json.dumps(record) + '\n')

    def reset(self, info, seed):
        self.last_count = int(info.get('cookies_in_target', 0))
        self.peak_count = self.last_count
        self.write({'event': 'reset', 'seed_metadata_only': seed,
                    'initial_target_count': self.last_count})

    def after_step(self, result, env):
        observation, reward, terminated, truncated, info = result
        count = int(info['cookies_in_target'])
        row = {
            'event': 'step', 'native_step': self.steps,
            'target_count': count, 'target_count_delta': count - self.last_count,
            'native_reward': float(reward), 'success': bool(info.get('success', False)),
            'success_hold_count': int(info.get('success_hold_count', 0)),
            'terminated': bool(terminated), 'truncated': bool(truncated),
            'safety_reason': info.get('safety_reason'),
        }
        if info.get('target_column_counts') is not None:
            row['target_column_counts'] = [int(v) for v in info['target_column_counts']]
        # Labels at t after step align with saved public observations at t+1.
        if (self.steps + 1) % 25 == 0 and hasattr(env, '_cookie_bodies'):
            row['geometry_offline_after_step'] = {
                'cookie_xyz': env.data.xpos[list(env._cookie_bodies)].tolist(),
                'cookie_quaternion_wxyz': env.data.xquat[list(env._cookie_bodies)].tolist(),
            }
        self.write(row)
        self.steps += 1
        self.last_count = count
        self.peak_count = max(self.peak_count, count)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stream.close()
        path = self.directory / 'process.jsonl.gz'
        with gzip.open(path, 'rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        summary = {
            'scope': 'Offline reward/label observer only; no fields added to policy observation',
            'steps': self.steps, 'final_target_count': self.last_count,
            'peak_target_count': self.peak_count,
            'uncompressed_sha256': sha,
        }
        (self.directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def attach_recorder(env, recorder):
    """Return the exact original reset/step objects and keep camera flags unchanged."""
    original_reset, original_step, original_close = env.reset, env.step, env.close

    def reset(*args, **kwargs):
        result = original_reset(*args, **kwargs)
        recorder.reset(result[1], kwargs.get('seed'))
        return result

    def step(action):
        result = original_step(action)
        recorder.after_step(result, env)
        return result

    def close():
        try:
            return original_close()
        finally:
            recorder.close()

    env.reset, env.step, env.close = reset, step, close
    return env
