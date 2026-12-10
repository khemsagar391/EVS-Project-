"""Create a small fake raw dataset to test the pipeline. NOT real data.

Writes data/raw/images/<scene>.tif and data/raw/masks/<scene>.tif.
Green rectangles are labelled woodland (2); a few grey squares are buildings (1).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--scenes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    img_dir = Path(args.out) / "images"
    msk_dir = Path(args.out) / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.scenes):
        h, w = 1024, 1536
        rgb = rng.integers(90, 170, (h, w, 3), dtype=np.uint8)
        label = np.zeros((h, w), dtype=np.uint8)
        for _ in range(6):
            y, x = rng.integers(0, h - 300), rng.integers(0, w - 300)
            dy, dx = rng.integers(100, 300), rng.integers(100, 300)
            rgb[y:y + dy, x:x + dx] = (60, 190, 60)  # greenish = woodland
            label[y:y + dy, x:x + dx] = 2
        for _ in range(3):
            y, x = rng.integers(0, h - 80), rng.integers(0, w - 80)
            rgb[y:y + 60, x:x + 60] = (200, 200, 200)
            label[y:y + 60, x:x + 60] = 1
        scene = f"scene_{i:02d}"
        cv2.imwrite(str(img_dir / f"{scene}.tif"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(msk_dir / f"{scene}.tif"), label)
    print(f"Wrote {args.scenes} synthetic scenes to {args.out}")


if __name__ == "__main__":
    main()
