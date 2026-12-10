import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from greencover.ood import check_aerial_domain, compute_flat_ratio


class _DummyClassifier(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self._logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, x):
        return self._logits.unsqueeze(0).expand(x.shape[0], -1)


def _dummy_transform(img):
    arr = np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def test_flat_ratio_uniform_vs_noisy():
    uniform = Image.new("RGB", (256, 256), color=(220, 220, 220))
    rng = np.random.default_rng(0)
    noisy = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
    assert compute_flat_ratio(uniform) > 0.95
    assert compute_flat_ratio(noisy) < 0.1


def test_rejects_confident_non_aerial_class():
    img = Image.new("RGB", (64, 64), color=(100, 120, 90))
    cats = ["jersey", "valley"]
    clf = _DummyClassifier([4.0, 0.0])  # ~98% jersey
    res = check_aerial_domain(img, classifier=clf, categories=cats, transforms=_dummy_transform)
    assert not res.is_valid
    assert res.top_label == "jersey"


def test_accepts_landscape_class():
    img = Image.new("RGB", (64, 64), color=(80, 140, 70))
    cats = ["jersey", "valley"]
    clf = _DummyClassifier([0.0, 4.0])  # ~98% valley
    res = check_aerial_domain(img, classifier=clf, categories=cats, transforms=_dummy_transform)
    assert res.is_valid
    assert res.top_label == "valley"


def test_accepts_low_confidence_diffuse_prediction():
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    cats = ["jersey", "envelope", "switch", "notebook"]
    clf = _DummyClassifier([0.2, 0.1, 0.0, 0.0])  # ~29% top-1, low flat_ratio
    res = check_aerial_domain(img, classifier=clf, categories=cats, transforms=_dummy_transform)
    assert res.is_valid
