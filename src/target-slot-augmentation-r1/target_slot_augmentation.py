"""Augment cookie-like chromatic pixels while preserving neutral box geometry."""
import torch


def augment_cookie_colors(images, generator):
    if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
        raise ValueError("Require floating NCHW RGB patches")
    maximum = images.amax(1, keepdim=True)
    minimum = images.amin(1, keepdim=True)
    saturation = (maximum - minimum) / maximum.clamp_min(.001)
    # Neutral rims, highlights and dark edges keep their original appearance.
    mask = ((saturation - .25) / .25).clamp(0, 1)
    tint = .1 + .9 * torch.rand(len(images), 3, 1, 1, generator=generator)
    tint = tint / tint.amax(1, keepdim=True)
    gain = .4 + .8 * torch.rand(len(images), 1, 1, 1, generator=generator)
    colored = (maximum * tint * gain).clamp(0, 1)
    return images * (1 - mask) + colored * mask
