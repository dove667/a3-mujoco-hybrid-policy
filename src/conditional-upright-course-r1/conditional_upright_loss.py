"""Balance orientation classes per image while excluding absent source cells."""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def masked_orientation_loss(logits, labels, active):
    if logits.shape != labels.shape or logits.shape != active.shape or logits.ndim != 2:
        raise ValueError("Require matching batch-by-source-cell tensors")
    valid = active > .5
    positive = valid & (labels > .5)
    negative = valid & ~positive
    loss = binary_cross_entropy_with_logits(logits, labels, reduction="none")
    class_means = []
    class_present = []
    for mask in (positive, negative):
        count = mask.sum(1)
        class_means.append((loss * mask).sum(1) / count.clamp_min(1))
        class_present.append((count > 0).to(loss.dtype))
    per_image = torch.stack(class_means).sum(0) / torch.stack(class_present).sum(0).clamp_min(1)
    nonempty = valid.any(1).to(loss.dtype)
    return (per_image * nonempty).sum() / nonempty.sum().clamp_min(1)
