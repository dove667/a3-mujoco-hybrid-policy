"""Run four paired video conditions independently of the active native evaluation."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys


def run(case, lane):
    output = lane / case['id']
    with (lane / (case['id'] + '.log')).open('x') as log:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name('replay_video.py')),
             case['source'], str(output)], stdout=log, stderr=subprocess.STDOUT)
    return {'id': case['id'], 'returncode': result.returncode,
            'summary': str(output / 'summary.json')}


def main():
    lane = Path(sys.argv[1]).resolve()
    plan = json.loads((lane / 'plan.json').read_text())
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run, case, lane) for case in plan['cases']]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            data = {'status': 'complete' if len(results) == len(plan['cases']) else 'running',
                    'received': len(results), 'expected': len(plan['cases']), 'results': results}
            (lane / 'summary.json').write_text(json.dumps(data, indent=2) + '\n')
            print(json.dumps(results[-1]), flush=True)
    if any(row['returncode'] for row in results):
        raise SystemExit('One or more exact video replays failed; preserve partial diagnostics')


if __name__ == '__main__':
    main()
