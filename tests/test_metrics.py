import numpy as np

from greencover.metrics import confusion_counts, cover_percent, segmentation_scores


def test_hand_computed_counts_and_scores():
    pred = np.array([1, 1, 0, 0], dtype=bool)
    gt = np.array([1, 0, 1, 0], dtype=bool)
    c = confusion_counts(pred, gt)
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    s = segmentation_scores(c)
    assert np.isclose(s["IoU"], 1 / 3)
    assert np.isclose(s["F1"], 0.5)
    assert np.isclose(s["Precision"], 0.5)
    assert np.isclose(s["Recall"], 0.5)
    assert np.isclose(s["PixelAccuracy"], 0.5)


def test_cover_percent():
    assert cover_percent(np.array([[1, 0], [0, 0]], dtype=bool)) == 25.0
    assert cover_percent(np.zeros((0, 0), dtype=bool)) == 0.0
