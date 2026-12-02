"""Execute frozen study plans through one bounded shared GPU worker pool."""

import argparse
import concurrent.futures
import json
from pathlib import Path
from run_episode_cases import write_json
from run_policy_course_holdout import evaluate_with_disk_floor


def load_cases(directories):
    tasks = []
    seen = set()
    for directory in directories:
        directory = directory.resolve()
        if (directory / 'summary.json').exists():
            raise ValueError(f'Preserve an existing study: {directory}')
        plan = json.loads((directory / 'plan.json').read_text())
        if len(plan['cases']) != plan['expected']:
            raise ValueError('Plan count differs from its declared quota')
        for case in plan['cases']:
            identifier = case['id']
            key = directory, identifier
            if Path(identifier).name != identifier or key in seen or (directory / identifier).exists():
                raise ValueError(f'Duplicate, unsafe or previously started case: {key}')
            seen.add(key)
            tasks.append((directory, case))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('studies', nargs='+', type=Path)
    parser.add_argument('--workers', type=int, default=8, choices=range(1,9))
    args = parser.parse_args()
    tasks = load_cases(args.studies)
    results = {directory.resolve(): [] for directory in args.studies}
    expected = {directory: sum(root == directory for root, case in tasks) for directory in results}
    for directory in results:
        write_json(directory / 'execution-context.json', {
            'shared_gpu_batch': str(args.directory.resolve()), 'total_workers': args.workers,
            'episode_quota': 'one seed per process, episodes1/workers1',
            'lease_artifacts': str(args.directory.resolve()),
            'shared_log': str(args.directory.resolve() / 'evaluations.log')})
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_with_disk_floor, case, directory): (directory,case)
                   for directory,case in tasks}
        for future in concurrent.futures.as_completed(futures):
            directory,case = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {**case, 'status':'runner_error', 'score':None, 'success':None,
                          'error':f'{type(error).__name__}: {error}'}
                folder = directory / case['id']
                folder.mkdir(exist_ok=True)
                if not (folder / 'receipt.json').exists():
                    write_json(folder / 'receipt.json',result)
            results[directory].append(result)
            summary = {'status':'complete' if len(results[directory]) == expected[directory] else 'running',
                       'received':len(results[directory]), 'expected':expected[directory],
                       'shared_gpu_batch':str(args.directory.resolve()), 'results':results[directory]}
            write_json(directory / 'summary.json',summary)
            if len(results[directory]) == expected[directory]:
                code = 0 if all(row['status']=='complete' for row in results[directory]) else 2
                (directory / 'status').write_text(str(code)+'\n')
            print(json.dumps({'study':directory.name, **result}),flush=True)
    non_complete = sum(row['status'] != 'complete' for rows in results.values() for row in rows)
    write_json(args.directory / 'summary.json', {
        'status':'complete', 'expected':len(tasks), 'received':sum(map(len,results.values())),
        'non_complete':non_complete,
        'studies':{str(directory):{'expected':expected[directory], 'received':len(rows),
                    'native_complete':sum(row['status']=='complete' for row in rows),
                    'successes':sum(row.get('success') is True for row in rows)}
                   for directory,rows in results.items()}})
    return 2 if non_complete else 0


if __name__ == '__main__':
    raise SystemExit(main())
