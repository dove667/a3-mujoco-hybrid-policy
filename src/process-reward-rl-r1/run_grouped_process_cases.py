"""Collect grouped native rollouts and archive closed traces without dropping failures."""
import argparse
import concurrent.futures
import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from validate_native_case_tasks import validate_cases
from run_rl_episode_cases import resume_cases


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
    command = [sys.executable, '-u', str(Path(__file__).with_name('native_grouped_process_cli.py')),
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
    if result['status'] == 'complete':
        if case['environment'].get('A3_RL_STOCHASTIC') != '1':
            raise ValueError('Grouped training requires stochastic decisions')
        if any(r['selection_mode'] != 'stochastic_training' for r in decisions):
            raise ValueError('Greedy evaluation is not grouped exploration')
        archives = []
        for name in ['policy-trace.json', 'frames/executed-actions.jsonl']:
            raw = folder / name
            compressed = raw.with_name(raw.name + '.gz')
            with raw.open('rb') as inp:
                before = hashlib.file_digest(inp, 'sha256').hexdigest()
            with raw.open('rb') as inp, gzip.open(compressed, 'xb', compresslevel=3) as out:
                shutil.copyfileobj(inp, out, length=1024**2)
            with gzip.open(compressed, 'rb') as inp:
                if hashlib.file_digest(inp, 'sha256').hexdigest() != before:
                    raise ValueError('Closed training trace archival mismatch')
            archives.append({'raw_path': str(raw), 'archive': str(compressed),
                             'original_sha256': before})
            raw.unlink()
        result['lossless_trace_archives'] = archives
    write(folder / 'receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', type=Path)
    parser.add_argument('--resume-deferred', action='store_true',
                        default=os.environ.get('A3_RESUME_DEFERRED') == '1')
    args = parser.parse_args()
    lane = args.lane.resolve()
    plan = json.loads((lane / 'plan.json').read_text())
    validate_cases(plan['cases'])
    if (lane / 'summary.json').exists():
        if not args.resume_deferred:
            raise FileExistsError('Preserve original process collection')
        previous = json.loads((lane / 'summary.json').read_text())
        pending, results = resume_cases(plan['cases'], previous, lane)
        if not pending:
            raise ValueError('No proven unexecuted disk deferrals to resume')
    else:
        if args.resume_deferred:
            raise ValueError('No closed collection to resume')
        pending, results = plan['cases'], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        futures = [pool.submit(run, case, lane) for case in pending]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            write(lane / 'summary.json', {
                'status': ('complete' if len(results) == len(plan['cases'])
                           and all(r['status'] == 'complete' for r in results)
                           else 'incomplete' if len(results) == len(plan['cases']) else 'running'),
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
