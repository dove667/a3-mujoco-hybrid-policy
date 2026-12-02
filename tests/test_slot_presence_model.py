"""Require shared RGB evidence rather than a source-position classifier input."""

import torch
from slot_presence_model import make_model


def test_identical_patches_have_identical_predictions_without_slot_ids():
    torch.set_num_threads(4)
    model = make_model().eval()
    one = torch.rand(1, 3, 16, 32)
    output = model(one.expand(80, -1, -1, -1).contiguous())
    assert output.shape == (80,)
    assert torch.allclose(output, output[:1].expand_as(output), atol=1e-6)


def test_small_model_supports_training():
    model = make_model()
    output = model(torch.rand(4, 3, 16, 32))
    output.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) < 50_000
