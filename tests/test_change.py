import numpy as np

from greencover.change import align_after_to_before, compute_change_summary, render_change_overlay
from greencover.inference import REFINED_CLASS_NAMES


def test_align_after_to_before_resizes_mismatch():
    after_map = np.zeros((20, 30), dtype=np.uint8)
    after_rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    aligned_map, aligned_rgb = align_after_to_before((40, 60), after_map, after_rgb)
    assert aligned_map.shape == (40, 60)
    assert aligned_rgb.shape == (40, 60, 3)


def test_compute_change_summary_detects_loss_gain_and_urban():
    before = np.zeros((10, 10), dtype=np.uint8)  # all grass (class 0)
    before[5:, 5:] = 5  # bare ground (25%)

    after = before.copy()
    after[:5, :5] = 1  # 25% grass -> building (loss + urban)
    after[5:, 5:] = 2  # 25% bare -> trees (gain)

    summary = compute_change_summary(before, after, REFINED_CLASS_NAMES)
    assert np.isclose(summary["veg_loss_pct"], 25.0)
    assert np.isclose(summary["veg_gain_pct"], 25.0)
    assert np.isclose(summary["urban_growth_pct"], 25.0)
    assert np.isclose(summary["green_delta_pp"], 0.0)
    assert summary["change_mask"].shape == (10, 10)
    assert np.count_nonzero(summary["change_mask"] == 1) == 25
    assert np.count_nonzero(summary["change_mask"] == 2) == 25


def test_render_change_overlay_shape_and_dtype():
    rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[:4, :4] = 1
    out = render_change_overlay(rgb, mask, opacity=0.5)
    assert out.shape == (16, 16, 3)
    assert out.dtype == np.uint8
