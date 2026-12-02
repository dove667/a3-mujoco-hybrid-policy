"""Train RGB-only source presence with globally seed-isolated reset data."""

import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from occupancy_labels import offline_source_mask
from occupancy_model import ARCHITECTURE, make_model
from source_origin_inputs import rgb_inputs


def load_data(roots):
    banks = {}
    for root in roots:
        rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
        expected = json.loads((root / 'plan.json').read_text())['expected']
        if len(rows) != expected or any(row['status'] != 'complete' for row in rows):
            raise ValueError(f'Incomplete reset data: {root}')
        for row in rows:
            images = {}
            for camera in ('front', 'left_wrist'):
                item = row['images'][camera]
                path = root / item['path']
                if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError(f'Image hash changed: {path}')
                images[camera] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            label = torch.from_numpy(offline_source_mask(row['reset_metadata']))
            banks.setdefault(row['split'], []).append((rgb_inputs(images, 'full'), label, row))
    data = {key: (torch.stack([v[0] for v in rows]), torch.stack([v[1] for v in rows]),
                  [v[2] for v in rows]) for key, rows in banks.items()}
    splits = {key: {row['seed'] for row in bank[2]} for key, bank in data.items()}
    if any(splits[a] & splits[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('Global seed leakage')
    if any(370000000 <= seed < 380000000 for seeds in splits.values() for seed in seeds):
        raise ValueError('Reserved evaluation seeds entered training data')
    return data


@torch.inference_mode()
def measure(model, bank, include_cases=False):
    model.eval()
    images, labels, rows = bank
    probability = torch.cat([model(chunk).sigmoid() for chunk in images.split(32)])
    prediction = probability >= .5
    truth = labels.bool()
    false_present = prediction & ~truth
    false_empty = ~prediction & truth
    result = {'contexts': len(rows), 'bce': float(F.binary_cross_entropy(probability, labels)),
              'cell_accuracy': float((prediction == truth).float().mean()),
              'exact_contexts': int((prediction == truth).all(1).sum()),
              'false_present': int(false_present.sum()), 'false_empty': int(false_empty.sum()),
              'groups': {}, 'windows': {}}
    for group in sorted({row['group'] for row in rows}):
        index = [i for i, row in enumerate(rows) if row['group'] == group]
        result['groups'][group] = {'contexts': len(index),
            'exact_contexts': int((prediction[index] == truth[index]).all(1).sum()),
            'false_present': int(false_present[index].sum()), 'false_empty': int(false_empty[index].sum())}
    # Each width is checked within a single 20-position source column.
    p = probability.reshape(-1, 4, 20)
    t = truth.reshape(-1, 4, 20)
    for count in (1, 2, 3, 4, 5):
        valid = t.unfold(2, count, 1).all(-1)
        for threshold in (.8, .9, .95):
            accepted = p.unfold(2, count, 1).amin(-1) >= threshold
            correct = accepted & valid
            result['windows'][f'{count}@{threshold}'] = {
                'accepted': int(accepted.sum()), 'correct': int(correct.sum()),
                'true_windows': int(valid.sum()), 'false_accepts': int((accepted & ~valid).sum()),
                'contexts_with_accept': int(accepted.flatten(1).any(1).sum())}
    if include_cases:
        result['cases'] = [{'group': row['group'], 'task': row['task'], 'seed': row['seed'],
                            'probability': prob.tolist(), 'offline_mask': label.int().tolist()}
                           for row, prob, label in zip(rows, probability, labels, strict=True)]
    return result


def train(data, checkpoint, rate, batch, output, steps):
    torch.manual_seed(26112601)
    model = make_model()
    initial = torch.load(checkpoint, map_location='cpu', weights_only=True)['weights']
    current = model.state_dict()
    reused = {key: value for key, value in initial.items()
              if key in current and current[key].shape == value.shape}
    model.load_state_dict(reused, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, rows = data['train']
    # The loss balances occupied and empty positions using training labels only.
    pos_weight = (1 - labels).sum() / labels.sum()
    generator = torch.Generator().manual_seed(26112602)
    best = None
    curve = []
    started = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(rows), (batch,), generator=generator)
        brightness = .8 + .4 * torch.rand((batch, 1, 1, 1), generator=generator)
        loss = F.binary_cross_entropy_with_logits(model((images[indices] * brightness).clamp(0, 1)),
                                                  labels[indices], pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = measure(model, data['validation'])
            curve.append({'step': step, 'loss': float(loss.detach()),
                          'validation_bce': validation['bce'],
                          'validation_exact_contexts': validation['exact_contexts'],
                          'elapsed_seconds': time.monotonic() - started})
            rank = validation['bce'], validation['false_present']
            if best is None or rank < best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
            print(json.dumps({'rate': rate, 'batch': batch, **curve[-1]}), flush=True)
    model.load_state_dict(best[2])
    path = output / f'lr{rate}-batch{batch}.pt'
    torch.save({'architecture': ARCHITECTURE, 'weights': model.state_dict(),
                'step': best[1], 'rate': rate, 'batch': batch,
                'input_contract': 'front+left_wrist RGB256, resize128x96, publicRGB only',
                'output_contract': '80 source-presence logits, column-major 4x20',
                'pretrained_backbone': str(checkpoint), 'reused_parameter_keys': list(reused)}, path)
    result = {'rate': rate, 'batch': batch, 'best_step': best[1], 'checkpoint': str(path),
              'validation': measure(model, data['validation']), 'curve': curve}
    (output / f'lr{rate}-batch{batch}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    data = load_data(args.data)
    (args.output / 'dataset-audit.json').write_text(json.dumps({
        'split_contexts': {k: len(v[2]) for k, v in data.items()},
        'group_counts': {k: dict(Counter(row['group'] for row in v[2])) for k, v in data.items()},
        'seed_splits': {k: sorted({row['seed'] for row in v[2]}) for k, v in data.items()},
        'input_basis': 'Existing public RGB only; offline scenario active IDs are labels, never model inputs'}, indent=2) + '\n')
    candidates = [train(data, args.checkpoint, rate, batch, args.output, args.steps)
                  for rate in (.001, .0003) for batch in (32, 64)]
    selected = min(candidates, key=lambda row: (row['validation']['bce'], row['validation']['false_present']))
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    torch.save(saved, args.output / 'selected.pt')
    model = make_model()
    model.load_state_dict(saved['weights'])
    report = {'selected': selected, 'candidates': candidates,
              'test': measure(model, data['test'], include_cases=True),
              'selection': 'Validation BCE then false-presence count; test inspected once after selection',
              'training_device': 'server CPU, four threads; GPUs remain exclusively leased to evaluations'}
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected_rate': selected['rate'], 'selected_batch': selected['batch'],
                      'test_exact': report['test']['exact_contexts'], 'test_contexts': report['test']['contexts']}), flush=True)


if __name__ == '__main__':
    main()
