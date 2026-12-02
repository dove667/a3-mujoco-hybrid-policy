"""Label existing development RGB through exact offline CPU action replays."""

import argparse
import concurrent.futures
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_target_motion_replay import ReplayAudit


def write_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class TargetLabelReplay(ReplayAudit):
    """Use simulator truth for offline labels; never export this as a policy."""

    def __init__(self, environment, actions, frames):
        super().__init__(environment, actions)
        self.frames = frames
        self.samples = []

    def act(self, observation, task=''):
        step = len(self.rows)
        action = super().act(observation, task)
        if step in self.frames:
            frame = self.frames[step]
            error = np.max(np.abs(np.asarray(frame['observation.eef_pose'])
                                  - observation['observation.eef_pose']))
            if error > 2e-6:
                raise ValueError(f'RGB timing mismatch at {step}: {error}')
            self.samples.append({
                'step': step, 'images': frame['images'],
                'public': {key: value for key, value in frame.items()
                           if key.startswith('observation.')},
                'offline_labels': {'target_xyz': self.rows[-1]['offline_target_xyz'],
                                   'target_yaw_rad': self.rows[-1]['offline_target_yaw']},
                'executed_phase': self.actions[step].get('executed_phase'),
            })
        return action


def collect_case(item):
    source = Path(item['source'])
    output = Path(item['output'])
    output.mkdir(exist_ok=False)
    actions = [json.loads(line) for line in (source / 'frames/executed-actions.jsonl').read_text().splitlines()][:item['max_steps']]
    frames = {row['step']: row for row in map(json.loads, (source / 'frames/public-frames.jsonl').read_text().splitlines())}
    benchmark = make_cookie_benchmark(item['task'], profile=item['profile'],
                                      protocol='course-v1', max_steps=len(actions))
    env = benchmark.create_env(render_cameras=False)
    replay = TargetLabelReplay(env, actions, frames)
    try:
        benchmark.run_episode(replay, item['seed'], env=env)
        samples = []
        for row in replay.samples:
            images = {}
            for camera, filename in row['images'].items():
                path = source / 'frames' / filename
                images[camera] = {'path': str(path),
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            samples.append({**row, 'images': images, 'case': item['id'],
                            'task': item['task'], 'profile': item['profile'],
                            'seed': item['seed'], 'split': item['split']})
        (output / 'samples.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in samples))
        result = {'id': item['id'], 'status': 'complete', 'split': item['split'],
                  'replayed_steps': len(replay.rows), 'samples': len(samples),
                  'max_wrist_prefix_error': max(row['wrist_prefix_error'] for row in replay.rows),
                  'source_actions_sha256': hashlib.sha256((source / 'frames/executed-actions.jsonl').read_bytes()).hexdigest()}
    except Exception as error:
        result = {'id': item['id'], 'status': 'error',
                  'error': f'{type(error).__name__}: {error}'}
    finally:
        env.close()
    write_json(output / 'receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    parser.add_argument('--max-steps', type=int, default=1200)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    sealed = json.loads((args.source / 'plan.json').read_text())
    receipts = json.loads((args.source / 'summary.json').read_text())['results']
    seed_halves = [list(sealed['seeds'][:5]), list(sealed['seeds'][5:])]
    generator = random.Random(2026112531)
    splits = {}
    for half in seed_halves:
        generator.shuffle(half)
        for split, selected in [('train', half[:3]), ('validation', half[3:4]), ('test', half[4:])]:
            splits.setdefault(split, []).extend(selected)
    seed_split = {seed: split for split, values in splits.items() for seed in values}
    cases = [{**row, 'source': str(args.source / row['id']),
              'output': str(args.output / row['id']), 'split': seed_split[row['seed']],
              'max_steps': args.max_steps}
             for row in receipts if row['status'] == 'complete' and row['group'] != 'bonus']
    write_json(args.output / 'plan.json', {
        'scope': 'Development labels only; native task evaluation remains separate',
        'source': str(args.source), 'expected': len(cases), 'seed_splits': splits,
        'excluded': 'Bonus and cases not complete when collection was frozen',
        'reserved_final_seed_interval': [370000000, 380000000],
        'replay_limit': args.max_steps, 'workers': args.workers,
        'images': 'References existing RGB JPEGs; no new video or image copy', 'cases': cases,
    })
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(collect_case, item) for item in cases]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            summary = {'received': len(results), 'expected': len(cases),
                       'errors': sum(row['status'] != 'complete' for row in results),
                       'samples': sum(row.get('samples', 0) for row in results),
                       'status': 'complete' if len(results) == len(cases) else 'running',
                       'results': results}
            write_json(args.output / 'summary.json', summary)
            print(json.dumps(results[-1]), flush=True)
    if any(row['status'] != 'complete' for row in results):
        raise RuntimeError('Incomplete replay labels; inspect original error receipts')
    with (args.output / 'samples.jsonl').open('w') as target:
        for item in cases:
            target.write((Path(item['output']) / 'samples.jsonl').read_text())


if __name__ == '__main__':
    main()
