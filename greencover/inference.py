"""Sliding-window U-Net inference at native resolution.

Tiles are 512 px with a fixed overlap. Probability maps are blended with a
Gaussian weight so tile borders contribute less than tile centres.
Supports both binary woodland models and multi-class land-cover models with TTA.
"""
import cv2
import numpy as np
import torch

from greencover import NUM_CLASSES, TILE_SIZE
from greencover.data import normalize_rgb
from greencover.indices import exg_value, vari_value


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return sorted(set(starts))


def _gaussian_window(tile):
    axis = np.linspace(-1.0, 1.0, tile)
    g = np.exp(-(axis ** 2) / (2 * 0.5 ** 2))
    return np.outer(g, g).astype(np.float32)


def _reflect_pad_rgb(rgb, ph, pw):
    """Pad (H, W, 3) uint8 image to (ph, pw, 3) using reflection to avoid black-border artifacts."""
    h, w = rgb.shape[:2]
    pad_h, pad_w = ph - h, pw - w
    if pad_h == 0 and pad_w == 0:
        return rgb
    if h > 1 and w > 1:
        return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


@torch.no_grad()
def predict_probability(model, rgb, device="cpu", tile=TILE_SIZE, overlap=64, batch_size=4):
    """Return a float32 (H, W) woodland probability map for an RGB uint8 image."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be >= 0 and smaller than the tile size")
    h, w = rgb.shape[:2]
    ph, pw = max(h, tile), max(w, tile)
    padded = _reflect_pad_rgb(rgb, ph, pw)

    stride = tile - overlap
    coords = [(y, x) for y in _starts(ph, tile, stride) for x in _starts(pw, tile, stride)]
    window = _gaussian_window(tile)
    acc = np.zeros((ph, pw), dtype=np.float32)
    weight = np.zeros((ph, pw), dtype=np.float32)

    model.eval()
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([padded[y:y + tile, x:x + tile] for y, x in chunk]).astype(np.float32) / 255.0
        batch = torch.from_numpy(batch.transpose(0, 3, 1, 2).copy()).to(device)
        probs = torch.sigmoid(model(batch))[:, 0].cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            acc[y:y + tile, x:x + tile] += p * window
            weight[y:y + tile, x:x + tile] += window
    return (acc / np.maximum(weight, 1e-6))[:h, :w]


def _predict_multiclass_single_view(
    model, rgb, device, tile=TILE_SIZE, overlap=64, batch_size=8, num_classes=NUM_CLASSES, imagenet_norm=True
):
    h, w = rgb.shape[:2]
    ph, pw = max(h, tile), max(w, tile)
    padded = _reflect_pad_rgb(rgb, ph, pw)

    stride = tile - overlap
    coords = [(y, x) for y in _starts(ph, tile, stride) for x in _starts(pw, tile, stride)]
    window = _gaussian_window(tile)
    acc = np.zeros((num_classes, ph, pw), dtype=np.float32)
    weight = np.zeros((ph, pw), dtype=np.float32)

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    model.eval()
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([padded[y:y + tile, x:x + tile] for y, x in chunk]).astype(np.float32) / 255.0
        if imagenet_norm:
            batch = normalize_rgb(batch)
        tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2).copy()).to(dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(tensor)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            acc[:, y:y + tile, x:x + tile] += p * window[None]
            weight[y:y + tile, x:x + tile] += window
    return (acc / np.maximum(weight[None], 1e-6))[:, :h, :w]


@torch.no_grad()
def predict_multiclass_probabilities(
    model, rgb, device="cpu", tile=TILE_SIZE, overlap=64, batch_size=8,
    num_classes=NUM_CLASSES, tta=True, imagenet_norm=True, tta_views=4, scales=(1.0,)
):
    """Return float32 (num_classes, H, W) probabilities with optional D4 TTA and multi-scale averaging."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be >= 0 and smaller than the tile size")
    if not scales:
        scales = (1.0,)
    kwargs = dict(
        tile=tile, overlap=overlap, batch_size=batch_size,
        num_classes=num_classes, imagenet_norm=imagenet_norm,
    )

    def _run_tta(img):
        probs = _predict_multiclass_single_view(model, img, device, **kwargs)
        if not tta:
            return probs
        if tta_views >= 8:
            acc = probs.copy()
            # Remaining 7 views of the D4 dihedral group
            acc += _predict_multiclass_single_view(model, img[:, ::-1], device, **kwargs)[:, :, ::-1]
            for k in (1, 2, 3):
                rot = np.rot90(img, k, axes=(0, 1))
                p_rot = _predict_multiclass_single_view(model, rot, device, **kwargs)
                acc += np.rot90(p_rot, -k, axes=(1, 2))
                rot_f = rot[:, ::-1]
                p_rot_f = _predict_multiclass_single_view(model, rot_f, device, **kwargs)[:, :, ::-1]
                acc += np.rot90(p_rot_f, -k, axes=(1, 2))
            return acc * (1.0 / 8.0)

        # 4x TTA: original, h-flip, v-flip, 90-degree rotation
        p_hf = _predict_multiclass_single_view(model, img[:, ::-1], device, **kwargs)[:, :, ::-1]
        p_vf = _predict_multiclass_single_view(model, img[::-1], device, **kwargs)[:, ::-1, :]
        p_r90 = _predict_multiclass_single_view(model, np.rot90(img, 1, axes=(0, 1)), device, **kwargs)
        p_r90 = np.rot90(p_r90, -1, axes=(1, 2))
        return (probs + p_hf + p_vf + p_r90) * 0.25

    h, w = rgb.shape[:2]
    if len(scales) == 1 and abs(scales[0] - 1.0) < 1e-6:
        return _run_tta(rgb)

    total = np.zeros((num_classes, h, w), dtype=np.float32)
    for s in scales:
        if abs(s - 1.0) < 1e-6:
            p_s = _run_tta(rgb)
        else:
            sw, sh = max(32, int(round(w * s))), max(32, int(round(h * s)))
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(rgb, (sw, sh), interpolation=interp)
            p_resized = _run_tta(resized)
            # Resize each class probability channel back to (H, W)
            p_s = np.stack(
                [cv2.resize(p_resized[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(num_classes)],
                axis=0,
            )
        total += p_s

    total /= float(len(scales))
    denom = np.maximum(total.sum(axis=0, keepdims=True), 1e-6)
    return total / denom


# Refined display classes (0..5):
#   0: Grass / Low Vegetation
#   1: Building
#   2: Trees / Woodland
#   3: Water Bodies
#   4: Road
#   5: Bare Ground / Other
REFINED_CLASS_NAMES = (
    "Grass / Low Vegetation",
    "Building",
    "Trees / Woodland",
    "Water Bodies",
    "Road",
    "Bare Ground / Other",
)


def smooth_probabilities(probs, sigma=0.7):
    """Apply light spatial Gaussian smoothing to (C, H, W) probabilities to reduce boundary jitter."""
    if sigma <= 0:
        return probs
    smoothed = np.stack(
        [cv2.GaussianBlur(probs[c], (0, 0), sigmaX=sigma, sigmaY=sigma) for c in range(probs.shape[0])],
        axis=0,
    )
    denom = np.maximum(smoothed.sum(axis=0, keepdims=True), 1e-6)
    return smoothed / denom


def remove_small_speckles(label_map, min_region_px=64):
    """Replace isolated connected components smaller than min_region_px with neighbor majority class."""
    if min_region_px <= 1:
        return label_map
    out = label_map.copy()
    h, w = out.shape
    classes = np.unique(out)
    if len(classes) <= 1:
        return out

    # Majority-neighbor fallback via 3x3 mode approximation (dilate most common surrounding class)
    small_mask = np.zeros((h, w), dtype=bool)
    for cid in classes:
        binary = (out == cid).astype(np.uint8)
        n_labels, cc, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl in range(1, n_labels):
            if stats[lbl, cv2.CC_STAT_AREA] < min_region_px:
                small_mask |= cc == lbl

    if not np.any(small_mask):
        return out

    # Replace small speckles using an iterative 5x5 neighborhood majority vote from non-speckle pixels
    valid = ~small_mask
    if not np.any(valid):
        return out
    kernel = np.ones((5, 5), dtype=np.float32)
    best_cls = out.copy()
    best_score = np.full((h, w), -1.0, dtype=np.float32)
    for cid in classes:
        vote = cv2.filter2D(((out == cid) & valid).astype(np.float32), -1, kernel)
        better = vote > best_score
        best_cls[better] = cid
        best_score[better] = vote[better]
    out[small_mask] = best_cls[small_mask]
    return out


def refine_landcover_map(probs, rgb, grass_exg_threshold=2.0, grass_vari_threshold=-0.02):
    """Convert (5, H, W) model probabilities + RGB into a 6-class map.

    LandCover.ai class 0 (Open Land / Background) includes both grass/meadows and
    bare soil/concrete. For open-land pixels, visible-band greenness (ExG / VARI)
    separates Grass / Low Vegetation (class 0) from Bare Ground / Other (class 5).
    """
    raw_pred = np.argmax(probs, axis=0).astype(np.uint8)
    open_land = raw_pred == 0
    exg = exg_value(rgb)
    vari = vari_value(rgb)
    is_grass = (exg > grass_exg_threshold) | (vari > grass_vari_threshold)
    refined = raw_pred.copy()
    refined[open_land & (~is_grass)] = 5
    return refined
