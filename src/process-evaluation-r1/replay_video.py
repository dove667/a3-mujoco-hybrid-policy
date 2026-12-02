"""Render sealed native motor trajectories with exact public-state replay checks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.diagnostics import EpisodeDiagnostic
from reconstruct_release_guard_actions import ForceVerifiedReplay


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CompressedDiagnostic(EpisodeDiagnostic):
    """Stream offline process labels separately from the replay policy observations."""

    def __init__(self, root, fps):
        super().__init__(root, fps)
        self.stream.close()
        (root / 'trace.jsonl').unlink()
        self.stream = gzip.open(root / 'trace.jsonl.gz', 'xt', compresslevel=3)

    def add_frame(self, *args, **kwargs):
        if self.step % 100 == 0 and shutil.disk_usage('/data1').free < 50.5 * 1024**3:
            raise RuntimeError('Diagnostic storage floor; preserve partial replay')
        return super().add_frame(*args, **kwargs)


class VideoReplay(ForceVerifiedReplay):
    requires_cameras = True

    @property
    def phase_name(self):
        index = max(0, len(self.rows) - 1)
        return self.actions[index]['executed_phase']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(exist_ok=False)
    case = json.loads((source / 'case.json').read_text())
    native = json.loads((source / 'native-report.json').read_text())['episodes'][0]
    path = source / 'frames/executed-actions.jsonl'
    source_sha = digest(path)
    actions = [json.loads(row) for row in path.read_text().splitlines()]
    if (native['seed'] != case['seed'] or native['steps'] != len(actions)
            or any(row['action_source'] != 'final_outer_policy_return' for row in actions)):
        raise ValueError('Require the sealed final native trajectory')
    benchmark = make_cookie_benchmark(case['task'], profile=case['profile'],
                                      protocol='course-v1', max_steps=len(actions))
    env = benchmark.create_env(render_cameras=True)
    actor = VideoReplay(env, actions)
    diagnostic = CompressedDiagnostic(output / 'video', benchmark.config.control_hz)
    result_data = {
        'scope': 'Exact diagnostic replay; no new policy decisions or native evaluation sample',
        'source': str(source), 'actions_sha256': source_sha, 'status': 'running',
    }
    try:
        result = benchmark.run_episode(actor, case['seed'], env=env, diagnostic=diagnostic)
        if (result.success != native['success'] or result.score != native['score']
                or len(actor.rows) != len(actions) or digest(path) != source_sha):
            raise ValueError('Replay differs from sealed native outcome')
        result_data.update(status='complete', steps=len(actor.rows),
                           native_pass=result.success, native_score=result.score,
                           max_eef_error=max(row['wrist_prefix_error'] for row in actor.rows),
                           max_force_error=actor.max_force_error)
    except Exception as error:
        result_data.update(status='replay_failed', error=str(error),
                           replayed_steps=len(actor.rows))
        raise
    finally:
        diagnostic.close()
        env.close()
        (output / 'summary.json').write_text(json.dumps(result_data, indent=2) + '\n')
    archive = output / 'video/trace.jsonl.gz'
    with gzip.open(archive, 'rb') as stream:
        uncompressed_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    result_data.update(trace_original_sha256=uncompressed_sha, trace_archive=str(archive),
                       videos=[str(p) for p in sorted((output / 'video').glob('*.mp4'))])
    (output / 'summary.json').write_text(json.dumps(result_data, indent=2) + '\n')
    print(json.dumps(result_data), flush=True)


if __name__ == '__main__':
    main()
