"""Sliding-window U-Net inference at native resolution.

Tiles are 512 px with a fixed overlap. Probability maps are blended with a
Gaussian weight so tile borders contribute less than tile centres.
Supports both binary woodland models and multi-class land-cover models with TTA.
"""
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


@torch.no_grad()
def predict_probability(model, rgb, device="cpu", tile=TILE_SIZE, overlap=64, batch_size=4):
    """Return a float32 (H, W) woodland probability map for an RGB uint8 image."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be >= 0 and smaller than the tile size")
    h, w = rgb.shape[:2]
    ph, pw = max(h, tile), max(w, tile)
    padded = np.zeros((ph, pw, 3), dtype=np.uint8)
    padded[:h, :w] = rgb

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
    padded = np.zeros((ph, pw, 3), dtype=np.uint8)
    padded[:h, :w] = rgb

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
    num_classes=NUM_CLASSES, tta=True, imagenet_norm=True
):
    """Return float32 (num_classes, H, W) probabilities with optional 4x dihedral TTA."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be >= 0 and smaller than the tile size")
    kwargs = dict(
        tile=tile, overlap=overlap, batch_size=batch_size,
        num_classes=num_classes, imagenet_norm=imagenet_norm,
    )
    probs = _predict_multiclass_single_view(model, rgb, device, **kwargs)
    if not tta:
        return probs

    # 3 additional views: horizontal flip, vertical flip, 90-degree rotation
    p_hf = _predict_multiclass_single_view(model, rgb[:, ::-1], device, **kwargs)[:, :, ::-1]
    p_vf = _predict_multiclass_single_view(model, rgb[::-1], device, **kwargs)[:, ::-1, :]
    p_r90 = _predict_multiclass_single_view(model, np.rot90(rgb, 1, axes=(0, 1)), device, **kwargs)
    p_r90 = np.rot90(p_r90, -1, axes=(1, 2))
    return (probs + p_hf + p_vf + p_r90) * 0.25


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
