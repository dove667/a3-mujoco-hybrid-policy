"""Collect official course reset RGB with seed-separated offline capacity labels."""

import argparse
import concurrent.futures
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.course_benchmark_cli import build_course_schedule


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


class ResetCapture:
    action_mode = 'cartesian_delta'
    requires_cameras = True

    def reset(self, context):
        self.finished = False
        self.observation = None

    def act(self, observation, task=''):
        self.observation = {
            key: value.copy() if hasattr(value, 'copy') else value
            for key, value in observation.items()
            if key in ('observation.images.front', 'observation.images.left_wrist',
                       'observation.state', 'observation.eef_pose', 'observation.force')
        }
        self.finished = True
        action = np.zeros(14)
        action[[6, 13]] = 2 * np.asarray(observation['observation.state'])[[7, 15]] - 1
        return action


def collect_group(case, seeds, root):
    folder = root / case['id'].replace('@', '-')
    folder.mkdir(exist_ok=False)
    benchmark = make_cookie_benchmark(case['task'], profile=case['profile'],
                                      protocol='course-v1', max_steps=1)
    env = benchmark.create_env(render_cameras=True)
    rows = []
    try:
        for split, seed in seeds:
            collector = ResetCapture()
            record = {'group': case['id'], 'task': case['task'], 'profile': case['profile'],
                      'seed': seed, 'split': split, 'purpose': 'initial images only, excluded from pass-rate evaluation'}
            try:
                benchmark.run_episode(collector, seed, env=env)
                obs = collector.observation
                if obs is None:
                    raise RuntimeError('Official runner did not deliver a public observation')
                images = {}
                for camera in ('front', 'left_wrist'):
                    image = obs[f'observation.images.{camera}']
                    path = folder / f'{seed}-{camera}.png'
                    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                        raise OSError(f'Could not save {path}')
                    images[camera] = {'path': str(path.relative_to(root)),
                                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                record.update(status='complete', images=images,
                              offline_labels={'capacity': 2 * benchmark.config.cookie_transfer.target_rows},
                              reset_metadata=benchmark.last_attempt_metadata)
            except Exception as error:
                record.update(status='reset_error', error_type=type(error).__name__, error=str(error))
            rows.append(record)
            write_json(folder / f'{seed}.json', record)
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / 'plan.json').exists():
        parser.error('Dataset manifest already exists')
    raw = random.Random(2026112519).sample(range(310000000, 320000000), 12)
    seeds = [('train' if i < 8 else 'validation' if i < 10 else 'test', seed)
             for i, seed in enumerate(raw)]
    cases, _, _ = build_course_schedule(episodes=1)
    write_json(output / 'plan.json', {'sampling_seed': 2026112519, 'seeds': seeds,
               'groups': cases, 'expected': 264, 'protocol': 'course-v1',
               'split_rule': 'same seed belongs to exactly one split across all tasks and profiles',
               'training_goal': 'repair capacity inference on current camera, box and source distributions'})
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(collect_group, case, seeds, output) for case in cases]
        for future in concurrent.futures.as_completed(futures):
            rows.extend(future.result())
            with (output / 'episodes.jsonl').open('w') as stream:
                for row in sorted(rows, key=lambda x: (x['group'], x['seed'])):
                    stream.write(json.dumps(row) + '\n')
            write_json(output / 'summary.json', {'received': len(rows), 'expected': 264,
                       'complete': sum(x['status'] == 'complete' for x in rows),
                       'reset_errors': sum(x['status'] != 'complete' for x in rows)})
            print(json.dumps({'groups_done': len(rows) // 12, 'received': len(rows)}), flush=True)


if __name__ == '__main__':
    main()
