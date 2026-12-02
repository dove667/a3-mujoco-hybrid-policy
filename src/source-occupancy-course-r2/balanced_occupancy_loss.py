"""Balance occupied and empty source positions independently in each image."""

from torch.nn import functional as F


def balanced_presence_loss(logits, labels):
    elements = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    occupied = labels.sum(1)
    empty = (1 - labels).sum(1)
    occupied_loss = (elements * labels).sum(1) / occupied.clamp_min(1)
    empty_loss = (elements * (1 - labels)).sum(1) / empty.clamp_min(1)
    classes = (occupied > 0).to(logits.dtype) + (empty > 0).to(logits.dtype)
    return ((occupied_loss + empty_loss) / classes).mean()
