"""Fit a public RGB source-grid origin using offline labels from course resets."""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from train_target_capacity_rgb_advanced import make_model

CENTER = torch.tensor([.09, .25], device='cuda')
SCALE = .03


def load_data(root):
    rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
    if len(rows) != 264 or any(row['status'] != 'complete' for row in rows):
        raise ValueError('Expected the complete frozen264 reset dataset')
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
        origin = np.asarray(scene.cookie_source_positions_m)[:5].mean(0)
        translation = np.asarray(row['reset_metadata']['source_bin_position'][:2]) - np.asarray(scene.source_bin_center_m)
        target = torch.tensor(origin + translation, dtype=torch.float32)
        views = []
        for camera in ('front', 'left_wrist'):
            item = row['images'][camera]
            path = root / item['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Image changed: {path}')
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            views.append(torch.from_numpy(cv2.resize(rgb, (128, 96))).permute(2, 0, 1).float() / 255)
        banks.setdefault(row['split'], []).append((torch.cat(views), target, row))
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
    prediction = torch.cat([model(chunk) for chunk in images.split(32)]) * SCALE + CENTER
    errors = torch.linalg.vector_norm(prediction - labels, dim=1) * 1000
    return {'mean_mm': float(errors.mean()), 'p95_mm': float(torch.quantile(errors, .95)),
            'total': len(rows), 'cases': [
                {'group': row['group'], 'seed': row['seed'], 'error_mm': float(error),
                 'label_xy': label.tolist(), 'predicted_xy': estimate.tolist()}
                for row, error, label, estimate in zip(rows, errors, labels, prediction, strict=True)]}


def train(data, rate, initialization, output):
    torch.manual_seed(26112523)
    model = make_model().cuda()
    if initialization == 'capacity_features':
        prior = torch.load(os.environ['A3_CAPACITY_WEIGHTS'], map_location='cpu', weights_only=True)['weights']
        final_prefix = str(len(model) - 1) + '.'
        features = {key: value for key, value in prior.items() if not key.startswith(final_prefix)}
        model.load_state_dict(features, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, _ = data['train']
    normalized = (labels - CENTER) / SCALE
    generator = torch.Generator().manual_seed(26112524)
    best = None
    curve = []
    for step in range(1, 2001):
        model.train()
        indices = torch.randint(len(images), (32,), generator=generator).cuda()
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
                          'validation_mean_mm': validation['mean_mm'], 'validation_p95_mm': validation['p95_mm']})
            rank = (validation['mean_mm'], validation['p95_mm'])
            if best is None or rank < best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    path = output / f'{initialization}-lr{rate}.pt'
    torch.save({'weights': {key: value.cpu() for key, value in model.state_dict().items()},
                'center': [.09, .25], 'scale': SCALE, 'step': best[1],
                'initialization': initialization, 'learning_rate': rate,
                'label': 'virtual first-column first-five source-grid center XY',
                'input': ['front RGB', 'left_wrist RGB']}, path)
    result = {'initialization': initialization, 'learning_rate': rate, 'best_step': best[1],
              'validation': measure(model, data['validation']), 'checkpoint': str(path), 'curve': curve}
    (output / f'{initialization}-lr{rate}.json').write_text(json.dumps(result, indent=2) + '\n')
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
    data = load_data(args.data)
    candidates = []
    for initialization in ('random', 'capacity_features'):
        for rate in (.001, .0003):
            result = train(data, rate, initialization, args.output)
            candidates.append(result)
            print(json.dumps({'initialization': initialization, 'rate': rate,
                              'validation_mm': result['validation']['mean_mm']}), flush=True)
    selected = min(candidates, key=lambda row: (row['validation']['mean_mm'], row['validation']['p95_mm']))
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    torch.save(saved, args.output / 'selected.pt')
    model = make_model().cuda()
    model.load_state_dict(saved['weights'])
    report = {'selected': selected, 'candidates': candidates, 'test': measure(model, data['test']),
              'split_counts': {key: len(value[2]) for key, value in data.items()},
              'label_basis': 'offline virtual grid origin from source-bin translation and source CAD; actor receives RGB only',
              'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'test_mean_mm': report['test']['mean_mm'], 'test_p95_mm': report['test']['p95_mm']}), flush=True)


if __name__ == '__main__':
    main()
