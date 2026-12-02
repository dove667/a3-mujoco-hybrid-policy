"""Train variable source-grid geometry across matched small and large reset data."""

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
from grid_model import CENTER, SCALE, interpolate_columns, make_grid_model, offline_endpoints, rgb_inputs


def load_data(roots):
    entries = {}
    configurations = {}
    for root in roots:
        rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
        expected = json.loads((root / 'plan.json').read_text())['expected']
        if len(rows) != expected or any(row['status'] != 'complete' for row in rows):
            raise ValueError(f'Incomplete reset dataset: {root}')
        for row in rows:
            key = row['task'], row['profile']
            if key not in configurations:
                configurations[key] = make_cookie_benchmark(row['task'], profile=row['profile'], protocol='course-v1').config.cookie_transfer
            scene = configurations[key]
            label = torch.from_numpy(offline_endpoints(scene, row['reset_metadata']))
            views = {}
            for camera in ('front', 'left_wrist'):
                item = row['images'][camera]
                path = root / item['path']
                if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError(f'Image changed: {path}')
                views[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            entries.setdefault(row['split'], []).append((rgb_inputs(views, 'full'), label, row))
    banks = {split: (torch.stack([r[0] for r in values]).cuda(),
                     torch.stack([r[1] for r in values]).cuda(), [r[2] for r in values])
             for split, values in entries.items()}
    seeds = {split: {row['seed'] for row in bank[2]} for split, bank in banks.items()}
    if seeds['train'] & seeds['validation'] or seeds['train'] & seeds['test'] or seeds['validation'] & seeds['test']:
        raise ValueError('Seed leakage between dataset splits')
    return banks


def sample_weights(rows, device):
    return torch.tensor([2. if row['task'] in ('2x5', '2x10') else 1. for row in rows], device=device)


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    images, labels, rows = bank
    prediction = torch.cat([model(chunk) for chunk in images.split(32)]) * SCALE + torch.tensor(CENTER, device=images.device)
    error = interpolate_columns(prediction) - interpolate_columns(labels)
    x_error = error[:, :, 0].abs() * 1000
    xy_error = torch.linalg.vector_norm(error, dim=2) * 1000
    weights = sample_weights(rows, images.device)
    report = {'mean_x_mm': float(x_error.mean()), 'p95_x_mm': float(torch.quantile(x_error, .95)),
              'mean_xy_mm': float(xy_error.mean()), 'p95_xy_mm': float(torch.quantile(xy_error, .95)),
              'weighted_x_mm': float((x_error.mean(1) * weights).sum() / weights.sum()),
              'contexts': len(rows), 'families': {}, 'cases': []}
    for capacity in (10, 20):
        indices = [i for i, row in enumerate(rows) if row['offline_labels']['capacity'] == capacity]
        values = x_error[indices]
        report['families'][str(capacity)] = {'contexts': len(indices), 'mean_x_mm': float(values.mean()),
                                            'p95_x_mm': float(torch.quantile(values, .95))}
    for row, estimate, label, errors in zip(rows, prediction, labels, x_error, strict=True):
        report['cases'].append({'group': row['group'], 'seed': row['seed'],
                                'capacity': row['offline_labels']['capacity'],
                                'predicted_endpoints': estimate.tolist(), 'label_endpoints': label.tolist(),
                                'mean_x_mm': float(errors.mean()), 'maximum_x_mm': float(errors.max())})
    return report


def train(data, rate, batch_size, output):
    torch.manual_seed(26112527)
    model = make_grid_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, rows = data['train']
    normalized = (labels - torch.tensor(CENTER, device=labels.device)) / SCALE
    weights = sample_weights(rows, 'cpu')
    generator = torch.Generator().manual_seed(26112528)
    best = None
    curve = []
    for step in range(1, 3001):
        model.train()
        indices = torch.multinomial(weights, batch_size, replacement=True, generator=generator).cuda()
        brightness = (.8 + .4 * torch.rand((batch_size, 1, 1, 1), generator=generator)).cuda()
        loss = F.smooth_l1_loss(model((images[indices] * brightness).clamp(0, 1)), normalized[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = measure(model, data['validation'])
            curve.append({'step': step, 'training_loss': float(loss.detach()),
                          'validation_weighted_x_mm': validation['weighted_x_mm'],
                          'validation_p95_x_mm': validation['p95_x_mm']})
            rank = validation['weighted_x_mm'], validation['p95_x_mm'], validation['mean_xy_mm']
            if best is None or rank < best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    path = output / f'lr{rate}-batch{batch_size}.pt'
    torch.save({'weights': {key: value.cpu() for key, value in model.state_dict().items()},
                'center': list(CENTER), 'scale': SCALE, 'input_mode': 'full',
                'step': best[1], 'rate': rate, 'batch_size': batch_size,
                'label': 'virtual first-five centers in source columns1 and4, XY endpoints',
                'row_pitch_m': .008833333333333333}, path)
    result = {'rate': rate, 'batch_size': batch_size, 'step': best[1], 'checkpoint': str(path),
              'validation': measure(model, data['validation']), 'curve': curve}
    (output / f'lr{rate}-batch{batch_size}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('datasets', nargs=2, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data = load_data(args.datasets)
    candidates = []
    for rate in (.001, .0003):
        for batch in (32, 64):
            result = train(data, rate, batch, args.output)
            candidates.append(result)
            print(json.dumps({'rate': rate, 'batch': batch, 'validation': result['validation']['weighted_x_mm']}), flush=True)
    selected = min(candidates, key=lambda row: (row['validation']['weighted_x_mm'], row['validation']['p95_x_mm'], row['validation']['mean_xy_mm']))
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    torch.save(saved, args.output / 'selected.pt')
    model = make_grid_model().cuda()
    model.load_state_dict(saved['weights'])
    result = {'selected': selected, 'candidates': candidates, 'test': measure(model, data['test']),
              'split_counts': {key: len(bank[2]) for key, bank in data.items()},
              'selection': 'validation weighted mean X across all four interpolated columns, then Xp95, then XYmean',
              'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'test': {key: value for key, value in result['test'].items() if key != 'cases'}}), flush=True)


if __name__ == '__main__':
    main()
