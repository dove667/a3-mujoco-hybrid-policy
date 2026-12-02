"""Recapture reset-only rows rejected by numerical gripper action-bound overshoot."""

import argparse
import json
from pathlib import Path

import numpy as np
import collect_capacity_resets

RAW_ACTION_RANGES = []


class BoundedResetCapture(collect_capacity_resets.ResetCapture):
    def act(self, observation, task=''):
        action = super().act(observation, task)
        RAW_ACTION_RANGES.append({'minimum': float(action.min()), 'maximum': float(action.max())})
        return np.clip(action, -1, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    root = args.dataset
    manifest = root / 'episodes.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    plan = json.loads((root / 'plan.json').read_text())
    if len(rows) != plan['expected']:
        raise ValueError('Collection must finish before repair')
    errors = [row for row in rows if row['status'] != 'complete']
    expected_error = 'cartesian_delta action values must remain in [-1, 1]'
    if any(row.get('error_type') != 'ContractError' or row.get('error') != expected_error for row in errors):
        raise ValueError('Unexpected reset error needs separate diagnosis')
    if not errors:
        print('No action-bound reset rows require recapture')
        return
    repair_root = root / 'action-bound-repair-r1'
    repair_root.mkdir(exist_ok=False)
    (repair_root / 'original-episodes.jsonl').write_bytes(manifest.read_bytes())
    (repair_root / 'original-summary.json').write_bytes((root / 'summary.json').read_bytes())
    collect_capacity_resets.ResetCapture = BoundedResetCapture
    groups = {case['id']: case for case in plan['groups']}
    replacements = {}
    for group in sorted({row['group'] for row in errors}):
        selected = [row for row in errors if row['group'] == group]
        captures = collect_capacity_resets.collect_group(
            groups[group], [(row['split'], row['seed']) for row in selected], repair_root
        )
        for capture in captures:
            if capture['status'] != 'complete':
                raise ValueError(f'Recapture failed: {capture}')
            for image in capture['images'].values():
                image['path'] = str(Path(repair_root.name) / image['path'])
            capture['repair_basis'] = 'same reset seed and public RGB; clip stationary hold action to native contract'
            replacements[capture['group'], capture['seed']] = capture
    repaired = [replacements.get((row['group'], row['seed']), row) for row in rows]
    temporary = manifest.with_suffix('.pending')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in repaired))
    temporary.replace(manifest)
    summary = {'received': len(repaired), 'expected': plan['expected'],
               'complete': sum(row['status'] == 'complete' for row in repaired),
               'reset_errors': sum(row['status'] != 'complete' for row in repaired),
               'original_action_bound_errors': len(errors), 'repaired': len(replacements),
               'raw_repaired_action_ranges': RAW_ACTION_RANGES,
               'original_receipts': str(repair_root / 'original-episodes.jsonl')}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (repair_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
