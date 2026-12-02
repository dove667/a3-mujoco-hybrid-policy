"""Collect a larger, independent source-localization dataset across large-box scenes."""

import argparse
import concurrent.futures
import json
import random
from pathlib import Path

from a3_dual_arm_sim.workflows.course_benchmark_cli import build_course_schedule
from collect_capacity_resets import collect_group


def write_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if (args.output / 'plan.json').exists():
        parser.error('Dataset already initialized')
    schedule, _, _ = build_course_schedule(episodes=1)
    cases = [row for row in schedule if row['task'].startswith('2x10')]
    assert len(cases) == 9
    raw = random.Random(2026112523).sample(range(350000000, 360000000), 120)
    seeds = [('train' if i < 80 else 'validation' if i < 100 else 'test', seed)
             for i, seed in enumerate(raw)]
    write_json(args.output / 'plan.json', {'sampling_seed': 2026112523, 'seeds': seeds,
               'groups': cases, 'expected': 1080, 'protocol': 'course-v1',
               'split_rule': '80/20/20 seeds shared across groups; disjoint from old data and frozen evaluation',
               'purpose': 'initial RGB and offline source-grid supervision only; not benchmark scores'})
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(collect_group, case, seeds, args.output) for case in cases]
        for future in concurrent.futures.as_completed(futures):
            rows.extend(future.result())
            with (args.output / 'episodes.jsonl').open('w') as stream:
                for row in sorted(rows, key=lambda row: (row['group'], row['seed'])):
                    stream.write(json.dumps(row) + '\n')
            write_json(args.output / 'summary.json', {'received': len(rows), 'expected': 1080,
                       'complete': sum(row['status'] == 'complete' for row in rows),
                       'reset_errors': sum(row['status'] != 'complete' for row in rows)})
            print(json.dumps({'received': len(rows), 'expected': 1080}), flush=True)


if __name__ == '__main__':
    main()
