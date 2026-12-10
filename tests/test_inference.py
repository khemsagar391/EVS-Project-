import numpy as np
import torch
from torch import nn

from greencover.inference import _starts, predict_probability


class ConstantLogit(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), self.value)


def test_starts_cover_the_whole_length():
    s = _starts(1000, 512, 448)
    assert s[0] == 0 and s[-1] == 1000 - 512
    assert all(b - a <= 448 for a, b in zip(s, s[1:]))
    assert _starts(300, 512, 448) == [0]


def test_probability_map_shape_for_awkward_sizes():
    rgb = np.random.default_rng(0).integers(0, 255, (700, 900, 3), dtype=np.uint8)
    probs = predict_probability(ConstantLogit(0.0), rgb, overlap=64)
    assert probs.shape == (700, 900)
    assert np.allclose(probs, 0.5, atol=1e-5)


def test_small_image_is_padded_and_cropped():
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    probs = predict_probability(ConstantLogit(2.0), rgb)
    assert probs.shape == (100, 120)
    assert np.allclose(probs, torch.sigmoid(torch.tensor(2.0)).item(), atol=1e-5)
