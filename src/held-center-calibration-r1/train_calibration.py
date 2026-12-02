"""Fit bounded public-state calibration with context-held-out model selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from held_pose_data import public_features, pose_labels


def inputs(row):
    predicted = np.asarray(row['prediction_center_tool'], dtype=float)
    if predicted.shape != (3,) or not np.isfinite(predicted).all():
        raise ValueError('Require the frozen public RGB pose estimate')
    return np.r_[public_features(row), predicted]


def fit(rows, penalty):
    x = np.stack([inputs(row) for row in rows])
    target = np.stack([pose_labels(row)[0][1:] -
                       np.asarray(row['prediction_center_tool'])[1:] for row in rows]) * 1000
    counts = {name: sum(row['case'] == name for row in rows) for name in {r['case'] for r in rows}}
    weight = np.asarray([1 / counts[row['case']] for row in rows])
    weight *= len(rows) / weight.sum()
    mean = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=weight))
    scale[scale < 1e-5] = 1.
    design = np.c_[np.clip((x - mean) / scale, -5, 5), np.ones(len(x))]
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[-1, -1] = 0.
    coefficient = np.linalg.solve(
        design.T @ (weight[:, None] * design) + regularizer,
        design.T @ (weight[:, None] * target))
    return {'input_contract': 'public56-plus-frozen-RGB-center3',
            'mean': mean.tolist(), 'scale': scale.tolist(),
            'coefficient_yz_mm': coefficient.tolist(), 'penalty': penalty,
            'maximum_delta_norm_m': .008}


def predict(model, row):
    x = np.clip((inputs(row) - model['mean']) / model['scale'], -5, 5)
    delta = np.r_[0., np.r_[x, 1.] @ np.asarray(model['coefficient_yz_mm']) / 1000]
    norm = np.linalg.norm(delta)
    if norm > model['maximum_delta_norm_m']:
        delta *= model['maximum_delta_norm_m'] / norm
    return np.asarray(row['prediction_center_tool']) + delta


def summarize(rows, model=None):
    error = []
    for row in rows:
        prediction = np.asarray(row['prediction_center_tool']) if model is None else predict(model, row)
        error.append(float(np.linalg.norm(prediction - pose_labels(row)[0]) * 1000))
    return {'samples': len(error), 'median_mm': float(np.median(error)),
            'p90_mm': float(np.quantile(error, .9))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve previous calibration experiments')
    rows = [json.loads(line) for line in args.samples.read_text().splitlines()]
    train = [r for r in rows if r['split'] == 'audit_train']
    validation = [r for r in rows if r['split'] == 'audit_validation']
    if {r['seed'] for r in train} & {r['seed'] for r in validation}:
        raise ValueError('A seed crosses calibration splits')
    contexts = sorted({r['case'] for r in train})
    if len(contexts) < 4 or not validation:
        raise ValueError('Require independent context selection and validation')
    trials = []
    for penalty in [10., 100.]:
        folds = []
        for context in contexts:
            fitting = [r for r in train if r['case'] != context]
            heldout = [r for r in train if r['case'] == context]
            result = summarize(heldout, fit(fitting, penalty))
            folds.append({'heldout_context': context, **result})
        score = float(np.mean([(r['median_mm'] + r['p90_mm']) / 2 for r in folds]))
        trials.append({'penalty': penalty, 'training_context_cv_score_mm': score, 'folds': folds})
    selected = min(trials, key=lambda r: r['training_context_cv_score_mm'])
    model = fit(train, selected['penalty'])
    baseline = summarize(validation)
    candidate = summarize(validation, model)
    by_case = {name: {'baseline': summarize([r for r in validation if r['case'] == name]),
                      'candidate': summarize([r for r in validation if r['case'] == name], model)}
               for name in sorted({r['case'] for r in validation})}
    eligible = (candidate['median_mm'] < baseline['median_mm']
                and candidate['p90_mm'] < baseline['p90_mm']
                and all(v['candidate']['p90_mm'] <= v['baseline']['p90_mm'] for v in by_case.values()))
    args.output.mkdir(parents=True)
    (args.output / 'model.json').write_text(json.dumps(model, indent=2) + '\n')
    result = {'status': 'complete', 'scope': 'Supervised offline calibration pilot; not integrated',
              'samples_sha256': hashlib.sha256(args.samples.read_bytes()).hexdigest(),
              'training_contexts': contexts, 'training_samples': len(train),
              'validation_contexts': sorted({r['case'] for r in validation}),
              'selection': 'Leave-one-training-context-out; validation excluded from model selection',
              'trials': trials, 'selected_penalty': selected['penalty'],
              'validation_baseline': baseline, 'validation_candidate': candidate,
              'by_validation_case': by_case, 'offline_eligible': eligible,
              'native_performance': 'Unmeasured; independent native evaluation required before adoption',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'trials'}))


if __name__ == '__main__':
    main()
