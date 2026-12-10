"""Temporal Before/After land-cover change detection helpers."""
import cv2
import numpy as np

GREEN_CLASSES = (0, 2)   # Grass / Low Vegetation, Trees / Woodland
BUILT_CLASSES = (1, 4)   # Building, Road

# Change mask codes:
#   0 = No major change
#   1 = Vegetation Loss (Green -> Non-Green)
#   2 = Vegetation Gain (Non-Green -> Green)
#   3 = New Built-up / Urbanization (Non-Built -> Building/Road, from non-green)
CHANGE_PALETTE = {
    1: ("Vegetation Loss", (239, 68, 68), "#ef4444"),
    2: ("Vegetation Gain", (34, 197, 94), "#22c55e"),
    3: ("New Built-up", (245, 158, 11), "#f59e0b"),
}


def align_after_to_before(before_shape, after_map, after_rgb=None):
    """Resize after_map (and optionally after_rgb) to match before_shape (H, W)."""
    bh, bw = before_shape[:2]
    ah, aw = after_map.shape[:2]
    if (ah, aw) != (bh, bw):
        after_map = cv2.resize(after_map, (bw, bh), interpolation=cv2.INTER_NEAREST)
    if after_rgb is not None and after_rgb.shape[:2] != (bh, bw):
        after_rgb = cv2.resize(after_rgb, (bw, bh), interpolation=cv2.INTER_LINEAR)
    return after_map, after_rgb


def compute_change_summary(before_map, after_map, class_names):
    """Compute pixel-level change mask and class-by-class transition metrics."""
    after_aligned, _ = align_after_to_before(before_map.shape, after_map)
    total = float(before_map.size)

    before_green = np.isin(before_map, GREEN_CLASSES)
    after_green = np.isin(after_aligned, GREEN_CLASSES)
    before_built = np.isin(before_map, BUILT_CLASSES)
    after_built = np.isin(after_aligned, BUILT_CLASSES)

    veg_loss = before_green & (~after_green)
    veg_gain = (~before_green) & after_green
    new_built = (~before_built) & after_built

    change_mask = np.zeros(before_map.shape, dtype=np.uint8)
    change_mask[new_built & (~veg_loss)] = 3
    change_mask[veg_gain] = 2
    change_mask[veg_loss] = 1

    before_green_pct = 100.0 * float(np.count_nonzero(before_green)) / total
    after_green_pct = 100.0 * float(np.count_nonzero(after_green)) / total
    before_built_pct = 100.0 * float(np.count_nonzero(before_built)) / total
    after_built_pct = 100.0 * float(np.count_nonzero(after_built)) / total

    class_rows = []
    for cid, name in enumerate(class_names):
        b_pct = 100.0 * float(np.count_nonzero(before_map == cid)) / total
        a_pct = 100.0 * float(np.count_nonzero(after_aligned == cid)) / total
        class_rows.append(
            {
                "Class": name,
                "Before (%)": round(b_pct, 2),
                "After (%)": round(a_pct, 2),
                "Change (pp)": round(a_pct - b_pct, 2),
            }
        )

    return {
        "change_mask": change_mask,
        "before_green_pct": before_green_pct,
        "after_green_pct": after_green_pct,
        "green_delta_pp": after_green_pct - before_green_pct,
        "before_built_pct": before_built_pct,
        "after_built_pct": after_built_pct,
        "built_delta_pp": after_built_pct - before_built_pct,
        "veg_loss_pct": 100.0 * float(np.count_nonzero(veg_loss)) / total,
        "veg_gain_pct": 100.0 * float(np.count_nonzero(veg_gain)) / total,
        "urban_growth_pct": 100.0 * float(np.count_nonzero(new_built)) / total,
        "class_rows": class_rows,
    }


def render_change_overlay(rgb, change_mask, opacity=0.55):
    """Overlay vegetation loss (red), gain (green), and new built-up (amber) onto rgb."""
    out = rgb.astype(np.float32).copy()
    for code, (_, color, _) in CHANGE_PALETTE.items():
        m = change_mask == code
        if np.any(m):
            out[m] = (1.0 - opacity) * out[m] + opacity * np.array(color, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
