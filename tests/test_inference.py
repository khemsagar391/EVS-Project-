import numpy as np
import torch
from torch import nn

from greencover.inference import (
    _starts,
    predict_multiclass_probabilities,
    predict_probability,
    remove_small_speckles,
    smooth_probabilities,
)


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


class ConstantMulticlassLogit(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.zeros((x.shape[0], self.num_classes, x.shape[2], x.shape[3]))
        out[:, 2] = 3.0
        return out


def test_multiclass_8x_tta_and_multiscale():
    rgb = np.random.default_rng(2).integers(0, 255, (200, 240, 3), dtype=np.uint8)
    probs = predict_multiclass_probabilities(
        ConstantMulticlassLogit(5),
        rgb,
        overlap=128,
        num_classes=5,
        tta=True,
        tta_views=8,
        scales=(0.75, 1.0, 1.25),
        imagenet_norm=False,
    )
    assert probs.shape == (5, 200, 240)
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-4)
    assert np.all(np.argmax(probs, axis=0) == 2)


def test_smooth_and_remove_small_speckles():
    probs = np.zeros((3, 64, 64), dtype=np.float32)
    probs[0] = 1.0
    smoothed = smooth_probabilities(probs, sigma=0.7)
    assert np.allclose(smoothed.sum(axis=0), 1.0, atol=1e-5)

    label_map = np.zeros((64, 64), dtype=np.uint8)
    label_map[20:23, 20:23] = 1  # 9 px speckle (< 64)
    cleaned = remove_small_speckles(label_map, min_region_px=64)
    assert np.all(cleaned == 0)
