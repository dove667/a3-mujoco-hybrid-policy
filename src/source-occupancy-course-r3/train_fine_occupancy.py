"""Compare fine spatial features with global or per-image occupancy balance."""

import argparse
import copy
import json
import time
from pathlib import Path
import cv2
import torch
from torch.nn import functional as F
from balanced_occupancy_loss import balanced_presence_loss
from fine_occupancy_model import ARCHITECTURE, make_model
from train_source_occupancy import load_data
from train_balanced_occupancy import assess


def train(data, checkpoint, rate, loss_mode, output):
    torch.manual_seed(26112601)
    model = make_model()
    initial = torch.load(checkpoint, map_location='cpu', weights_only=True)['weights']
    current = model.state_dict()
    reused = {key: value for key, value in initial.items()
              if key in current and current[key].shape == value.shape}
    model.load_state_dict(reused, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    images, labels, rows = data['train']
    pos_weight = (1 - labels).sum() / labels.sum()
    generator = torch.Generator().manual_seed(26112602)
    best = None
    curve = []
    started = time.monotonic()
    for step in range(1, 2001):
        model.train()
        indices = torch.randint(len(rows), (32,), generator=generator)
        brightness = .8 + .4 * torch.rand((32, 1, 1, 1), generator=generator)
        logits = model((images[indices] * brightness).clamp(0, 1))
        loss = (balanced_presence_loss(logits, labels[indices]) if loss_mode == 'per_image'
                else F.binary_cross_entropy_with_logits(logits, labels[indices], pos_weight=pos_weight))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            validation = assess(model, data['validation'])
            curve.append({'step': step, 'loss': float(loss.detach()),
                          'validation_balanced_bce': validation['balanced_bce'],
                          'validation_exact_contexts': validation['exact_contexts'],
                          'elapsed_seconds': time.monotonic() - started})
            rank = validation['balanced_bce'], validation['false_present']
            if best is None or rank < best[0]:
                best = rank, step, copy.deepcopy(model.state_dict())
            print(json.dumps({'rate': rate, 'loss_mode': loss_mode, **curve[-1]}), flush=True)
    model.load_state_dict(best[2])
    path = output / f'{loss_mode}-lr{rate}.pt'
    torch.save({'architecture': ARCHITECTURE, 'weights': model.state_dict(),
                'step': best[1], 'rate': rate, 'batch': 32, 'loss_mode': loss_mode,
                'input_contract': 'front+left_wrist RGB256, resize128x96, publicRGB only',
                'output_contract': '80 source-presence logits, column-major4x20',
                'pretrained_backbone': str(checkpoint), 'reused_parameter_keys': list(reused)}, path)
    result = {'rate': rate, 'loss_mode': loss_mode, 'best_step': best[1], 'checkpoint': str(path),
              'validation': assess(model, data['validation']), 'curve': curve}
    (output / f'{loss_mode}-lr{rate}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    data = load_data(args.data)
    candidates = [train(data, args.checkpoint, rate, loss, args.output)
                  for loss in ('global', 'per_image') for rate in (.001, .0003)]
    selected = min(candidates, key=lambda row: (row['validation']['balanced_bce'], row['validation']['false_present']))
    saved = torch.load(selected['checkpoint'], map_location='cpu', weights_only=True)
    torch.save(saved, args.output / 'selected.pt')
    model = make_model()
    model.load_state_dict(saved['weights'])
    result = {'selected': selected, 'candidates': candidates,
              'test': assess(model, data['test'], include_cases=True),
              'selection': 'validation per-image balancedBCE then false-presence count; test once',
              'comparison': 'stride4 instead of stride8; same RGB/data/splits/seed/batch32/steps, two losses and two learning rates'}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'selected_rate': selected['rate'], 'selected_loss': selected['loss_mode'],
                      'test_exact': result['test']['exact_contexts'], 'test_contexts': result['test']['contexts']}), flush=True)


if __name__ == '__main__':
    main()
