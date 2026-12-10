"""Tiling, scene-level splits and the tile dataset.

Tile files are named <scene>_r<row>_c<col>.png and stored losslessly.
Masks hold the raw LandCover class labels (0..4).
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from greencover import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, TILE_SIZE, WOODLAND_CLASS

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)


def normalize_rgb(image):
    """Normalize float32 HxWx3 RGB in [0, 1] with ImageNet mean/std."""
    return (image - _MEAN) / _STD


def tile_name(scene, row, col):
    return f"{scene}_r{row:03d}_c{col:03d}"


def parse_tile_name(name):
    scene, row, col = name.rsplit("_", 2)
    return scene, int(row[1:]), int(col[1:])


def make_splits(scenes, seed, val_frac=0.15, test_frac=0.15):
    """Split whole scenes into train/val/test so no scene appears twice."""
    scenes = sorted(set(scenes))
    if len(scenes) < 3:
        raise ValueError("At least 3 scenes are needed for train, val and test splits.")
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_test = max(1, round(len(scenes) * test_frac))
    n_val = max(1, round(len(scenes) * val_frac))
    test = scenes[:n_test]
    val = scenes[n_test:n_test + n_val]
    train = scenes[n_test + n_val:]
    if not train:
        raise ValueError("Split leaves no training scenes; add more scenes.")
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def save_splits(path, splits):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=2), encoding="utf-8")


def load_splits(path):
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    seen = set()
    for name in ("train", "val", "test"):
        overlap = seen & set(splits[name])
        if overlap:
            raise ValueError(f"Scenes appear in more than one split: {sorted(overlap)}")
        seen |= set(splits[name])
    return splits


def tile_grid(height, width, tile=TILE_SIZE):
    """Yield (row, col, y0, x0) for complete non-overlapping tiles only."""
    for r in range(height // tile):
        for c in range(width // tile):
            yield r, c, r * tile, c * tile


def augment_pair(image, target, color_jitter=False):
    """Random rotation, flips and radiometric jitter (image only).

    Geometric transforms are applied identically to image and target.
    """
    k = np.random.randint(4)
    image = np.rot90(image, k, axes=(0, 1))
    target = np.rot90(target, k, axes=(0, 1))
    if np.random.rand() < 0.5:
        image, target = image[:, ::-1], target[:, ::-1]
    if np.random.rand() < 0.5:
        image, target = image[::-1], target[::-1]

    contrast = np.random.uniform(0.8, 1.2)
    brightness = np.random.uniform(-0.1, 0.1)
    image = np.clip((image - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    if color_jitter:
        # Mild gamma & per-channel gain to generalize across different satellite sensors
        if np.random.rand() < 0.5:
            gamma = np.random.uniform(0.85, 1.15)
            image = np.power(np.clip(image, 1e-6, 1.0), gamma)
        if np.random.rand() < 0.5:
            gains = np.random.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            image = np.clip(image * gains, 0.0, 1.0)

    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(target)


class TileDataset(Dataset):
    """Tiles belonging to the given scenes.

    When num_classes == 1 (legacy binary woodland mode), returns (3, H, W) float32
    in [0, 1] and (1, H, W) float32 binary mask.
    When num_classes > 1 (multi-class mode), returns (3, H, W) ImageNet-normalized
    float32 tensor and (H, W) int64 class mask.
    """

    def __init__(self, tile_dir, scenes, augment=False, num_classes=1, imagenet_norm=False):
        tile_dir = Path(tile_dir)
        scenes = set(scenes)
        self.items = []
        for image_path in sorted((tile_dir / "images").glob("*.png")):
            scene, _, _ = parse_tile_name(image_path.stem)
            if scene not in scenes:
                continue
            mask_path = tile_dir / "masks" / image_path.name
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask missing for tile {image_path.name}: {mask_path}")
            self.items.append((image_path, mask_path))
        if not self.items:
            raise FileNotFoundError(f"No tiles found in {tile_dir} for the requested scenes.")
        self.augment = augment
        self.num_classes = int(num_classes)
        self.imagenet_norm = bool(imagenet_norm or self.num_classes > 1)

    def __len__(self):
        return len(self.items)

    def load_arrays(self, index):
        """Return (image float32 HxWx3 in [0,1], target mask HxW)."""
        image_path, mask_path = self.items[index]
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        label = np.asarray(Image.open(mask_path).convert("L"))
        if self.num_classes == 1:
            target = (label == WOODLAND_CLASS).astype(np.float32)
        else:
            target = np.clip(label, 0, self.num_classes - 1).astype(np.int64)
        return image, target

    def __getitem__(self, index):
        image, target = self.load_arrays(index)
        if self.augment:
            image, target = augment_pair(image, target, color_jitter=(self.num_classes > 1))
        if self.imagenet_norm:
            image = normalize_rgb(image)
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if self.num_classes == 1:
            y = torch.from_numpy(np.ascontiguousarray(target[None]))
        else:
            y = torch.from_numpy(np.ascontiguousarray(target))
        return x, y

    def tile_names(self):
        return [p[0].stem for p in self.items]
