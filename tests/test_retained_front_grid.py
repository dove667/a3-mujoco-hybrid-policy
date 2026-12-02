"""Check current-image inference while retaining an initial world-coordinate grid."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from retained_front_grid import FrontGridScope


class MeanModel(torch.nn.Module):
    def forward(self, image):
        return image.mean((1, 2, 3))


class Sampler:
    def sample(self, image, endpoints):
        self.last_grid = np.array(endpoints, copy=True)
        patches = np.repeat(np.asarray(image)[None], 80, axis=0)
        validity = np.ones(80)
        validity[0] = 0.9
        return patches, validity, None


def make_reader():
    def original(observation):
        raise AssertionError("Moving-wrist grid predictor must not be queried")

    return SimpleNamespace(
        model=MeanModel(), sampler=Sampler(), read=original, read_calls=1
    )


def observation(value):
    return {
        "observation.images.front": np.full((16, 32, 3), value, dtype=np.uint8),
        "observation.images.left_wrist": np.zeros((16, 32, 3), dtype=np.uint8),
    }


def test_uses_current_front_image_not_cached_scores():
    reader = make_reader()
    scope = FrontGridScope(reader, [0.07, 0.25, 0.23, 0.25])
    a, b = reader.read(observation(0)), reader.read(observation(255))
    assert a[1] == pytest.approx(0.5)
    assert b[1] == pytest.approx(torch.sigmoid(torch.tensor(1.0)).item())
    assert scope.calls == 2 and reader.read_calls == 3
    scope.restore()


def test_moving_wrist_image_does_not_change_world_grid():
    reader = make_reader()
    grid = np.array([0.07, 0.25, 0.23, 0.25])
    scope = FrontGridScope(reader, grid)
    grid[:] = 100
    a = observation(100)
    b = observation(100)
    b["observation.images.left_wrist"][:] = 255
    np.testing.assert_array_equal(reader.read(a), reader.read(b))
    np.testing.assert_array_equal(reader.last_endpoints, [0.07, 0.25, 0.23, 0.25])
    scope.restore()


def test_clipped_slot_stays_uncertain():
    reader = make_reader()
    scope = FrontGridScope(reader, [0.07, 0.25, 0.23, 0.25])
    scores = reader.read(observation(255))
    assert scores[0] == 0.5
    scope.restore()


def test_restores_exact_original_reader():
    reader = make_reader()
    original = reader.read
    scope = FrontGridScope(reader, [0.07, 0.25, 0.23, 0.25])
    scope.restore()
    assert reader.read is original


def test_does_not_overwrite_later_wrapper():
    reader = make_reader()
    scope = FrontGridScope(reader, [0.07, 0.25, 0.23, 0.25])
    reader.read = lambda observation: None
    with pytest.raises(ValueError):
        scope.restore()


def test_invalid_grid_rejected_before_installation():
    reader = make_reader()
    original = reader.read
    with pytest.raises(ValueError):
        FrontGridScope(reader, [np.nan, 0, 0, 0])
    assert reader.read is original
