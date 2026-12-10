"""Tile raw scenes into 512x512 PNG patches and write scene-level splits.

Input:  <raw>/images/<scene>.tif (RGB) and <raw>/masks/<scene>.tif (single band labels)
Output: <out>/images, <out>/masks (lossless PNG), <out>/splits.json
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from greencover import TILE_SIZE
from greencover.data import make_splits, parse_tile_name, save_splits, tile_grid, tile_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/tiles")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    img_dir, msk_dir = raw / "images", raw / "masks"
    scenes = sorted(p.stem for p in img_dir.glob("*.tif") if (msk_dir / p.name).exists())
    if not scenes:
        raise FileNotFoundError(f"No matching image/mask pairs in {raw}")

    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    splits = make_splits(scenes, seed=args.seed)
    save_splits(out / "splits.json", splits)
    split_of = {s: name for name, items in splits.items() for s in items}

    written = 0
    for scene in scenes:
        bgr = cv2.imread(str(img_dir / f"{scene}.tif"), cv2.IMREAD_COLOR)
        label = cv2.imread(str(msk_dir / f"{scene}.tif"), cv2.IMREAD_UNCHANGED)
        if bgr is None or label is None:
            raise IOError(f"Could not read scene {scene}")
        if label.ndim != 2:
            raise ValueError(f"Mask for {scene} must be single band, got shape {label.shape}")
        if bgr.shape[:2] != label.shape:
            raise ValueError(f"Image and mask sizes differ for {scene}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for r, c, y, x in tile_grid(*label.shape, tile=TILE_SIZE):
            name = tile_name(scene, r, c)
            Image.fromarray(rgb[y:y + TILE_SIZE, x:x + TILE_SIZE]).save(out / "images" / f"{name}.png")
            Image.fromarray(label[y:y + TILE_SIZE, x:x + TILE_SIZE].astype(np.uint8), mode="L").save(
                out / "masks" / f"{name}.png")
            written += 1

    print(f"Scenes: {len(scenes)}  tiles written: {written}")
    for split in ("train", "val", "test"):
        n = sum(1 for p in (out / "images").glob("*.png") if split_of[parse_tile_name(p.stem)[0]] == split)
        print(f"  {split:5s}: {len(splits[split])} scenes, {n} tiles")


if __name__ == "__main__":
    main()
