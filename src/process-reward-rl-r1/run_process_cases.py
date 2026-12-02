"""Collect complete native process rollouts with public actor inputs and explicit quotas."""
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from validate_native_case_tasks import validate_cases


def write(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(case, lane):
    if shutil.disk_usage('/data1').free < 52 * 1024**3:
        result = dict(case, status='deferred_disk_floor', success=None)
        write(lane / (case['id'] + '.deferred.json'), result)
        return result
    folder = lane / case['id']
    folder.mkdir(exist_ok=False)
    budget = 12000 if case['task'].startswith('2x10') else 6000
    command = [sys.executable, '-u', str(Path(__file__).with_name('native_process_cli.py')),
               '--protocol', 'course-v1', '--task', case['task'], '--profile', case['profile'],
               '--policy', case['policy'], '--episodes', '1', '--seed-start', str(case['seed']),
               '--workers', '1', '--max-steps', str(budget),
               '--output', str(folder / 'native-report.json')]
    write(folder / 'case.json', dict(case, command=command))
    environment = {**os.environ, **case['environment'],
                   'A3_PUBLIC_FRAME_DIR': str(folder / 'frames')}
    with (folder / 'run.log').open('x') as log:
        process = subprocess.run(command, env=environment, cwd='/data1/zsh/a3_dual_arm_sim',
                                 stdout=log, stderr=subprocess.STDOUT)
    result = dict(case, returncode=process.returncode)
    if process.returncode or not (folder / 'native-report.json').exists():
        result.update(status='execution_error', success=None)
    else:
        native = json.loads((folder / 'native-report.json').read_text())
        episodes = native['episodes']
        if len(episodes) != 1 or episodes[0]['seed'] != case['seed']:
            raise ValueError('Native process quota/seed mismatch')
        episode = episodes[0]
        recorded = json.loads((folder / 'process/summary.json').read_text())
        if recorded['steps'] != episode['steps']:
            raise ValueError('Process reward steps differ from native actions')
        with gzip.open(folder / 'process/process.jsonl.gz', 'rt') as stream:
            rewards = [json.loads(row) for row in stream]
        if len([r for r in rewards if r['event'] == 'reset']) != 1:
            raise ValueError('Unexpected process reset')
        steps = [r for r in rewards if r['event'] == 'step']
        if len(steps) != episode['steps'] or [r['native_step'] for r in steps] != list(range(len(steps))):
            raise ValueError('Process reward trace is incomplete')
        trace = json.loads((folder / 'policy-trace.json').read_text())
        decisions = [r for r in trace if r.get('event') == 'placement_residual_decision']
        if any(not 0 <= r['native_step'] < episode['steps'] for r in decisions):
            raise ValueError('Decision/process time alignment is missing')
        result.update(status='complete', success=episode['success'], score=episode['score'],
                      max_score=episode['max_score'], steps=episode['steps'],
                      decisions=len(decisions), nonzero_decisions=sum(r['residual_action'] != 0 for r in decisions))
    write(folder / 'receipt.json', result)
    return result


def main():
    lane = Path(sys.argv[1]).resolve()
    plan = json.loads((lane / 'plan.json').read_text())
    validate_cases(plan['cases'])
    if (lane / 'summary.json').exists():
        raise FileExistsError('Preserve original process collection')
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        futures = [pool.submit(run, case, lane) for case in plan['cases']]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            write(lane / 'summary.json', {
                'status': 'complete' if len(results) == len(plan['cases']) else 'running',
                'received': len(results), 'expected': len(plan['cases']),
                'native_completed': sum(r['status'] == 'complete' for r in results),
                'native_successes': sum(r.get('success') is True for r in results),
                'results': results,
            })
            print(json.dumps(results[-1]), flush=True)
    if any(r['status'] != 'complete' for r in results):
        raise SystemExit('Incomplete process collection; preserve all outcomes')


if __name__ == '__main__':
    main()
