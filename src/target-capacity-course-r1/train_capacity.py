"""Compare learning rate and batch size for RGB capacity prediction on course-v1."""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from train_target_capacity_rgb_advanced import make_model


def load_data(root):
    manifest = json.loads((root / 'plan.json').read_text())
    rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
    if len(rows) != manifest['expected']:
        raise ValueError('Dataset is not complete; do not train on a partial manifest')
    seeds = dict((seed, split) for split, seed in manifest['seeds'])
    banks = {}
    fingerprints = {}
    errors = []
    for row in rows:
        if row['status'] != 'complete':
            errors.append(row)
            continue
        if seeds[row['seed']] != row['split']:
            raise ValueError('Seed split changed')
        images = []
        pair_hash = hashlib.sha256()
        for camera in ('front', 'left_wrist'):
            item = row['images'][camera]
            path = root / item['path']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError(f'Image changed: {path}')
            pair_hash.update(raw)
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            if not rgb.any():
                raise ValueError(f'Empty camera frame: {path}')
            images.append(torch.from_numpy(cv2.resize(rgb, (128, 96))).permute(2, 0, 1).float() / 255)
        key = pair_hash.hexdigest()
        previous = fingerprints.setdefault(key, row['split'])
        if previous != row['split']:
            raise ValueError('Duplicate RGB pair crossed a seed split')
        label = {10: 0, 20: 1}[row['offline_labels']['capacity']]
        banks.setdefault(row['split'], []).append((torch.cat(images), label, row))
    data = {}
    for split in ('train', 'validation', 'test'):
        entries = banks[split]
        data[split] = (torch.stack([x[0] for x in entries]).cuda(),
                       torch.tensor([x[1] for x in entries], device='cuda'), [x[2] for x in entries])
    return data, errors


@torch.inference_mode()
def measure(model, bank):
    model.eval()
    images, labels, rows = bank
    logits = torch.cat([model(chunk) for chunk in images.split(32)])
    probability = logits.softmax(1)
    prediction = logits.argmax(1)
    return {'correct': int((prediction == labels).sum()), 'total': len(labels),
            'loss': float(F.cross_entropy(logits, labels)),
            'cases': [{'group': row['group'], 'seed': row['seed'],
                       'capacity': 10 if int(label) == 0 else 20,
                       'predicted': 10 if int(guess) == 0 else 20,
                       'probability_20': float(p[1])}
                      for row, label, guess, p in zip(rows, labels, prediction, probability, strict=True)]}


def augment(images, generator):
    batch = len(images)
    random = torch.rand((batch, 6), generator=generator)
    angle = (random[:, 0] * 10 - 5) * math.pi / 180
    scale = .9 + random[:, 1] * .2
    reflection = torch.where(random[:, 2] < .5, -1., 1.)
    matrix = torch.zeros((batch, 2, 3))
    matrix[:, 0, 0] = angle.cos() * scale * reflection
    matrix[:, 0, 1] = -angle.sin() * scale
    matrix[:, 1, 0] = angle.sin() * scale * reflection
    matrix[:, 1, 1] = angle.cos() * scale
    matrix[:, :, 2] = (random[:, 3:5] - .5) * .16
    grid = F.affine_grid(matrix.cuda(), images.shape, align_corners=False)
    result = F.grid_sample(images, grid, padding_mode='border', align_corners=False)
    brightness = (.8 + .4 * random[:, 5]).cuda()[:, None, None, None]
    return (result * brightness).clamp(0, 1)


def train(data, rate, batch_size, output):
    torch.manual_seed(26112519)
    model = make_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, _ = data['train']
    classes = [torch.where(labels == k)[0] for k in (0, 1)]
    generator = torch.Generator().manual_seed(26112520)
    curve = []
    best = None
    for step in range(1, 1001):
        model.train()
        selected = torch.cat([members[torch.randint(len(members), (batch_size // 2,), generator=generator).cuda()]
                              for members in classes])
        batch = augment(images[selected], generator)
        loss = F.cross_entropy(model(batch), labels[selected])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            score = measure(model, data['validation'])
            curve.append({'step': step, 'train_loss': float(loss.detach()),
                          'validation_correct': score['correct'], 'validation_loss': score['loss']})
            rank = (score['correct'], -score['loss'])
            if best is None or rank > best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    checkpoint = output / f'lr{rate}-batch{batch_size}.pt'
    torch.save({'weights': state, 'learning_rate': rate, 'batch_size': batch_size,
                'step': best[1], 'image_size': [128, 96], 'cameras': ['front', 'left_wrist']}, checkpoint)
    result = {'learning_rate': rate, 'batch_size': batch_size, 'best_step': best[1],
              'validation': measure(model, data['validation']), 'curve': curve,
              'checkpoint': str(checkpoint), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    (output / f'lr{rate}-batch{batch_size}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data, reset_errors = load_data(args.dataset)
    baseline = make_model().cuda()
    baseline.load_state_dict(torch.load(os.environ['A3_CAPACITY_WEIGHTS'], map_location='cpu', weights_only=True)['weights'])
    old = {split: measure(baseline, data[split]) for split in ('validation', 'test')}
    del baseline
    candidates = []
    for rate in (.001, .0003):
        for batch_size in (16, 32):
            result = train(data, rate, batch_size, args.output)
            candidates.append(result)
            print(json.dumps({key: result[key] for key in ('learning_rate', 'batch_size', 'best_step')}), flush=True)
    selected = max(candidates, key=lambda x: (x['validation']['correct'], -x['validation']['loss']))
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    model = make_model().cuda()
    model.load_state_dict(saved['weights'])
    torch.save(saved, args.output / 'selected.pt')
    report = {'selected': selected, 'candidates': candidates, 'old': old,
              'test': measure(model, data['test']), 'reset_errors': reset_errors,
              'split_counts': {split: len(bank[1]) for split, bank in data.items()},
              'selection': 'validation correct then validation CE only; test never selects weights',
              'parameters': sum(p.numel() for p in model.parameters())}
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'test': [report['test']['correct'], report['test']['total']],
                      'old_test': [old['test']['correct'], old['test']['total']]}), flush=True)


if __name__ == '__main__':
    main()
