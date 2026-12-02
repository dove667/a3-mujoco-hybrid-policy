"""Fit a public RGB source-grid origin using offline labels from course resets."""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from train_target_capacity_rgb_advanced import make_model
from source_origin_inputs import rgb_inputs, offline_grid_origin

CENTER = (.09, .25)
SCALE = .03


def load_data(root, input_mode):
    rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
    expected = json.loads((root / 'plan.json').read_text())['expected']
    if len(rows) != expected or any(row['status'] != 'complete' for row in rows):
        raise ValueError('Expected all declared reset receipts to be complete')
    banks = {}
    configurations = {}
    for row in rows:
        if row['offline_labels']['capacity'] != 20:
            continue
        if row['group'] not in configurations:
            configurations[row['group']] = make_cookie_benchmark(
                row['task'], profile=row['profile'], protocol='course-v1', max_steps=1
            ).config.cookie_transfer
        scene = configurations[row['group']]
        target = torch.from_numpy(offline_grid_origin(scene, row['reset_metadata']))
        views = {}
        for camera in ('front', 'left_wrist'):
            item = row['images'][camera]
            path = root / item['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Image changed: {path}')
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            views[camera] = rgb
        banks.setdefault(row['split'], []).append((rgb_inputs(views, input_mode), target, row))
    data = {}
    for split, entries in banks.items():
        data[split] = (torch.stack([x[0] for x in entries]).cuda(),
                       torch.stack([x[1] for x in entries]).cuda(), [x[2] for x in entries])
    train_seeds = {row['seed'] for row in data['train'][2]}
    if any(train_seeds.intersection(row['seed'] for row in data[split][2]) for split in ('validation', 'test')):
        raise ValueError('Seed leakage')
    return data


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    images, labels, rows = bank
    prediction = torch.cat([model(chunk) for chunk in images.split(32)]) * SCALE + torch.tensor(CENTER, device=images.device)
    errors = torch.linalg.vector_norm(prediction - labels, dim=1) * 1000
    x_errors = (prediction[:, 0] - labels[:, 0]).abs() * 1000
    weights = torch.tensor([2. if row['task'] == '2x10' else 1. for row in rows], device=images.device)
    return {'mean_mm': float(errors.mean()), 'p95_mm': float(torch.quantile(errors, .95)),
            'mean_x_mm': float(x_errors.mean()), 'p95_x_mm': float(torch.quantile(x_errors, .95)),
            'assessment_weighted_x_mm': float((x_errors * weights).sum() / weights.sum()),
            'total': len(rows), 'cases': [
                {'group': row['group'], 'seed': row['seed'], 'error_mm': float(error),
                 'label_xy': label.tolist(), 'predicted_xy': estimate.tolist()}
                for row, error, label, estimate in zip(rows, errors, labels, prediction, strict=True)]}


def train(data, rate, input_mode, output):
    torch.manual_seed(26112523)
    model = make_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, rows = data['train']
    sampling_weights = torch.tensor([2. if row['task'] == '2x10' else 1. for row in rows])
    normalized = (labels - torch.tensor(CENTER, device=labels.device)) / SCALE
    generator = torch.Generator().manual_seed(26112524)
    best = None
    curve = []
    for step in range(1, 3001):
        model.train()
        indices = torch.multinomial(sampling_weights, 32, replacement=True, generator=generator).cuda()
        brightness = (.8 + .4 * torch.rand((32, 1, 1, 1), generator=generator)).cuda()
        # Pose labels remain fixed; augment photometry without moving image geometry.
        batch = (images[indices] * brightness).clamp(0, 1)
        loss = F.smooth_l1_loss(model(batch), normalized[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = measure(model, data['validation'])
            curve.append({'step': step, 'train_loss': float(loss.detach()),
                          'validation_mean_mm': validation['mean_mm'], 'validation_p95_mm': validation['p95_mm'],
                          'validation_mean_x_mm': validation['mean_x_mm'], 'validation_p95_x_mm': validation['p95_x_mm'],
                          'validation_assessment_weighted_x_mm': validation['assessment_weighted_x_mm']})
            rank = (validation['assessment_weighted_x_mm'], validation['p95_x_mm'], validation['mean_mm'])
            if best is None or rank < best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    path = output / f'{input_mode}-lr{rate}.pt'
    torch.save({'weights': {key: value.cpu() for key, value in model.state_dict().items()},
                'center': [.09, .25], 'scale': SCALE, 'step': best[1],
                'input_mode': input_mode, 'learning_rate': rate,
                'label': 'virtual first-column first-five source-grid center XY',
                'input': ['front RGB', 'left_wrist RGB']}, path)
    result = {'input_mode': input_mode, 'learning_rate': rate, 'best_step': best[1],
              'validation': measure(model, data['validation']), 'checkpoint': str(path), 'curve': curve}
    (output / f'{input_mode}-lr{rate}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    candidates = []
    for input_mode in ('full', 'source_crop'):
        data = load_data(args.data, input_mode)
        for rate in (.001, .0003):
            result = train(data, rate, input_mode, args.output)
            candidates.append(result)
            print(json.dumps({'input_mode': input_mode, 'rate': rate,
                              'validation_mm': result['validation']['mean_mm']}), flush=True)
    selected = min(candidates, key=lambda row: (row['validation']['assessment_weighted_x_mm'], row['validation']['p95_x_mm'], row['validation']['mean_mm']))
    data = load_data(args.data, selected['input_mode'])
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    torch.save(saved, args.output / 'selected.pt')
    model = make_model().cuda()
    model.load_state_dict(saved['weights'])
    report = {'selected': selected, 'candidates': candidates, 'test': measure(model, data['test']),
              'split_counts': {key: len(value[2]) for key, value in data.items()},
              'label_basis': 'offline virtual grid origin from source-bin translation and source CAD; actor receives RGB only',
              'selection': 'validation assessment-weighted X error then X p95 then XY mean; standard tasks weighted2 as official episode mixture',
              'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'test_mean_mm': report['test']['mean_mm'], 'test_p95_mm': report['test']['p95_mm']}), flush=True)


if __name__ == '__main__':
    main()
