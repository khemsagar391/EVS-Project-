"""Choose decision thresholds on the VALIDATION split only.

For U-Net, ExG and VARI this sweeps a grid, scores each setting by pooled
pixel IoU and by mean absolute per-tile cover error, and records the best
setting for each criterion. Settings at a grid boundary are flagged, because
the true optimum may lie outside the grid.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from greencover.data import TileDataset, load_splits
from greencover.indices import exg_mask, vari_mask
from greencover.metrics import add_counts, confusion_counts, cover_percent, segmentation_scores
from greencover.model import load_model
from greencover.utils import get_device

UNET_GRID = [round(t, 2) for t in np.arange(0.20, 0.801, 0.05)]
EXG_GRID = [float(t) for t in range(-20, 121, 5)]
VARI_GRID = [round(t, 2) for t in np.arange(-0.20, 0.801, 0.05)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/seed_42")
    parser.add_argument("--tiles", default="data/tiles")
    parser.add_argument("--out", default="configs/thresholds.json")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = get_device()
    model, _ = load_model(Path(args.run) / "best.pt", device)
    splits = load_splits(Path(args.tiles) / "splits.json")
    dataset = TileDataset(args.tiles, splits["val"], augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    grids = {
        "U-Net": [("U-Net", t) for t in UNET_GRID],
        "ExG": [("ExG", t) for t in EXG_GRID],
        "VARI": [("VARI", t) for t in VARI_GRID],
    }
    counts = {key: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for g in grids.values() for key in g}
    abs_err = {key: [] for key in counts}

    with torch.no_grad():
        for x, y in loader:
            probs = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
            gt_batch = y.numpy()[:, 0] >= 0.5
            rgb_batch = np.round(x.numpy().transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)
            for i in range(len(gt_batch)):
                gt = gt_batch[i]
                gt_cover = cover_percent(gt)
                rgb = rgb_batch[i]
                for key in counts:
                    method, t = key
                    if method == "U-Net":
                        pred = probs[i] >= t
                    elif method == "ExG":
                        pred = exg_mask(rgb, t)
                    else:
                        pred = vari_mask(rgb, t)
                    counts[key] = add_counts(counts[key], confusion_counts(pred, gt))
                    abs_err[key].append(abs(cover_percent(pred) - gt_cover))

    rows = []
    for key in counts:
        scores = segmentation_scores(counts[key])
        rows.append({"method": key[0], "threshold": key[1], "val_IoU": scores["IoU"],
                     "val_F1": scores["F1"], "val_patch_MAE_pp": float(np.mean(abs_err[key]))})

    result = {"source_split": "val", "run": str(args.run), "grid_warnings": []}
    for method, grid in grids.items():
        mrows = [r for r in rows if r["method"] == method]
        best_iou = max(mrows, key=lambda r: r["val_IoU"])
        best_mae = min(mrows, key=lambda r: r["val_patch_MAE_pp"])
        edges = {min(r["threshold"] for r in mrows), max(r["threshold"] for r in mrows)}
        entry = {}
        for name, best in (("highest_iou", best_iou), ("lowest_cover_error", best_mae)):
            at_edge = best["threshold"] in edges
            entry[name] = {"threshold": best["threshold"], "val_IoU": best["val_IoU"],
                           "val_patch_MAE_pp": best["val_patch_MAE_pp"], "at_grid_edge": at_edge}
            if at_edge:
                result["grid_warnings"].append(
                    f"{method} {name} threshold {best['threshold']} is at the grid edge; extend the grid.")
        result[method] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sweep = out.with_name(out.stem + "_sweep.csv")
    with sweep.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for method in grids:
        for name, v in result[method].items():
            print(f"{method:5s} {name:19s} threshold={v['threshold']}  val IoU={v['val_IoU']:.4f}  "
                  f"val MAE={v['val_patch_MAE_pp']:.2f} pp  edge={v['at_grid_edge']}")
    for w in result["grid_warnings"]:
        print("WARNING:", w)
    print(f"Saved {out} and {sweep}")


if __name__ == "__main__":
    main()
