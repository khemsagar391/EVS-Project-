"""Final held-out evaluation on the TEST split. Run once per trained model.

Supports multi-class checkpoints (reporting mIoU, mF1, PixelAccuracy and
per-class IoU/F1/Precision/Recall/Scene MAE for all 5 LandCover.ai classes)
as well as legacy binary woodland checkpoints.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from greencover import CLASS_NAMES
from greencover.data import TileDataset, load_splits, parse_tile_name
from greencover.indices import exg_mask, vari_mask
from greencover.metrics import (
    add_counts,
    confusion_counts,
    cover_percent,
    multiclass_confusion_matrix,
    multiclass_scores,
    segmentation_scores,
)
from greencover.model import load_model
from greencover.utils import get_device

BOOTSTRAP = 2000
DARK_LUMA = 40        # 0-255 luminance below which a pixel counts as shadow
MIN_SCENES_FOR_CI = 5
SHADOW_SHARE = 0.25   # tile is "shadowy" if at least this share of pixels is dark


def luminance(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_multiclass(model, ckpt, args, device):
    cfg = ckpt["config"]
    num_classes = int(cfg["num_classes"])
    imagenet_norm = bool(cfg.get("imagenet_norm", True))
    splits = load_splits(Path(args.tiles) / "splits.json")
    test_ds = TileDataset(
        args.tiles, splits["test"], augment=False,
        num_classes=num_classes, imagenet_norm=imagenet_norm,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    names = test_ds.tile_names()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
    scene_cm = {}
    scene_pred_px = {}
    scene_gt_px = {}
    scene_total_px = {}

    use_amp = device.type == "cuda"
    idx = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            truths = y.numpy()
            for i in range(len(truths)):
                scene = parse_tile_name(names[idx])[0]
                cm_tile = multiclass_confusion_matrix(preds[i], truths[i], num_classes=num_classes)
                cm_total += cm_tile
                scene_cm[scene] = scene_cm.get(scene, 0) + cm_tile
                if scene not in scene_pred_px:
                    scene_pred_px[scene] = np.zeros(num_classes, dtype=np.int64)
                    scene_gt_px[scene] = np.zeros(num_classes, dtype=np.int64)
                    scene_total_px[scene] = 0
                scene_pred_px[scene] += np.bincount(preds[i].ravel(), minlength=num_classes)[:num_classes]
                scene_gt_px[scene] += np.bincount(truths[i].ravel(), minlength=num_classes)[:num_classes]
                scene_total_px[scene] += truths[i].size
                idx += 1

    scores = multiclass_scores(cm_total, class_names=CLASS_NAMES[:num_classes])
    scenes = sorted(scene_cm)
    rows = []
    for c_idx, cname in enumerate(CLASS_NAMES[:num_classes]):
        sc = scores["per_class"][cname]
        scene_errs = [
            100.0 * abs(scene_pred_px[s][c_idx] - scene_gt_px[s][c_idx]) / scene_total_px[s]
            for s in scenes
        ]
        gt_pct = 100.0 * sum(scene_gt_px[s][c_idx] for s in scenes) / sum(scene_total_px.values())
        pred_pct = 100.0 * sum(scene_pred_px[s][c_idx] for s in scenes) / sum(scene_total_px.values())
        rows.append({
            "class_id": c_idx,
            "class_name": cname,
            "IoU": round(sc["IoU"], 4),
            "F1": round(sc["F1"], 4),
            "Precision": round(sc["Precision"], 4),
            "Recall": round(sc["Recall"], 4),
            "gt_cover_pct": round(gt_pct, 3),
            "pred_cover_pct": round(pred_pct, 3),
            "scene_MAE_pp": round(float(np.mean(scene_errs)), 3),
        })

    with (out / "multiclass_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "run": str(args.run),
        "arch": cfg.get("arch"),
        "best_epoch": cfg.get("best_epoch"),
        "test_tiles": len(test_ds),
        "test_scenes": len(scenes),
        "mIoU": round(scores["mIoU"], 4),
        "mF1": round(scores["mF1"], 4),
        "PixelAccuracy": round(scores["PixelAccuracy"], 4),
        "per_class": rows,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Test: {len(test_ds)} tiles from {len(scenes)} scenes")
    print(f"Overall mIoU: {scores['mIoU']:.4f} | mF1: {scores['mF1']:.4f} | PixelAccuracy: {scores['PixelAccuracy']:.4f}")
    for r in rows:
        print(
            f"  [{r['class_id']}] {r['class_name']:20s} | IoU={r['IoU']:.4f} | F1={r['F1']:.4f} "
            f"| Prec={r['Precision']:.4f} | Rec={r['Recall']:.4f} | Scene MAE={r['scene_MAE_pp']:.2f} pp"
        )
    print(f"Saved multi-class results to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/multiclass_resnet34")
    parser.add_argument("--tiles", default="data/tiles")
    parser.add_argument("--thresholds", default="configs/thresholds.json")
    parser.add_argument("--out", default="results/multiclass_resnet34")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = get_device()
    model, ckpt = load_model(Path(args.run) / "best.pt", device)
    if int(ckpt["config"].get("num_classes", 1)) > 1:
        evaluate_multiclass(model, ckpt, args, device)
        return

    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    splits = load_splits(Path(args.tiles) / "splits.json")
    test_ds = TileDataset(args.tiles, splits["test"], augment=False)
    train_ds = TileDataset(args.tiles, splits["train"], augment=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_fracs = [float((train_ds.load_arrays(i)[1] >= 0.5).mean()) for i in range(len(train_ds))]
    const_cover = 100.0 * float(np.mean(train_fracs))

    configs = []
    for method in ("U-Net", "ExG", "VARI"):
        for selection in ("highest_iou", "lowest_cover_error"):
            configs.append((f"{method}@{selection}", method, thresholds[method][selection]["threshold"]))
    configs.append(("Constant@train_mean", "Constant", None))

    counts = {c[0]: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for c in configs}
    tiles = []
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    names = test_ds.tile_names()
    idx = 0
    with torch.no_grad():
        for x, y in loader:
            probs = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
            rgb_batch = np.round(x.numpy().transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)
            gt_batch = y.numpy()[:, 0] >= 0.5
            for i in range(len(gt_batch)):
                rgb, gt = rgb_batch[i], gt_batch[i]
                lum = luminance(rgb)
                rec = {"tile": names[idx], "scene": parse_tile_name(names[idx])[0],
                       "luma": float(lum.mean()), "dark_share": float((lum < DARK_LUMA).mean()),
                       "gt_px": int(gt.sum()), "total_px": gt.size, "gt_cover": cover_percent(gt), "cfg": {}}
                for label, method, t in configs:
                    if method == "U-Net":
                        pred = probs[i] >= t
                    elif method == "ExG":
                        pred = exg_mask(rgb, t)
                    elif method == "VARI":
                        pred = vari_mask(rgb, t)
                    else:
                        pred = np.zeros_like(gt)
                    c = confusion_counts(pred, gt)
                    counts[label] = add_counts(counts[label], c)
                    cover = const_cover if method == "Constant" else cover_percent(pred)
                    rec["cfg"][label] = {**c, "pred_cover": cover, "pred_px": int(np.asarray(pred).sum())}
                tiles.append(rec)
                idx += 1

    scenes = sorted({t["scene"] for t in tiles})
    rng = np.random.default_rng(0)
    results, scene_rows = [], []
    for label, _, _ in configs:
        per_scene = {}
        for s in scenes:
            ts = [t for t in tiles if t["scene"] == s]
            c = {k: sum(t["cfg"][label][k] for t in ts) for k in ("tp", "fp", "fn", "tn")}
            pred_px = sum(t["cfg"][label]["pred_px"] for t in ts)
            total = sum(t["total_px"] for t in ts)
            gt_px = sum(t["gt_px"] for t in ts)
            pred_frac = const_cover / 100.0 if label.startswith("Constant") else pred_px / total
            per_scene[s] = {"counts": c, "pred_frac": pred_frac, "gt_frac": gt_px / total,
                            "patch_abs_err_sum": sum(abs(t["cfg"][label]["pred_cover"] - t["gt_cover"]) for t in ts),
                            "patches": len(ts)}
            scene_rows.append({"config": label, "scene": s, "pred_cover_pct": 100 * pred_frac,
                               "true_cover_pct": 100 * gt_px / total,
                               "abs_error_pp": 100 * abs(pred_frac - gt_px / total)})

        scores = segmentation_scores(counts[label])
        patch_err = [abs(t["cfg"][label]["pred_cover"] - t["gt_cover"]) for t in tiles]
        scene_err = [abs(v["pred_frac"] - v["gt_frac"]) * 100 for v in per_scene.values()]

        boot_iou, boot_patch, boot_scene = [], [], []
        keys = list(per_scene)
        for _ in range(BOOTSTRAP):
            pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
            c = {k: sum(per_scene[s]["counts"][k] for s in pick) for k in ("tp", "fp", "fn", "tn")}
            boot_iou.append(segmentation_scores(c)["IoU"])
            n_patch = sum(per_scene[s]["patches"] for s in pick)
            boot_patch.append(sum(per_scene[s]["patch_abs_err_sum"] for s in pick) / n_patch)
            boot_scene.append(np.mean([abs(per_scene[s]["pred_frac"] - per_scene[s]["gt_frac"]) * 100 for s in pick]))

        results.append({
            "config": label, "IoU": scores["IoU"], "IoU_ci_lo": ci(boot_iou)[0], "IoU_ci_hi": ci(boot_iou)[1],
            "F1": scores["F1"], "Precision": scores["Precision"], "Recall": scores["Recall"],
            "PixelAccuracy": scores["PixelAccuracy"],
            "patch_MAE_pp": float(np.mean(patch_err)),
            "patch_MAE_ci_lo": ci(boot_patch)[0], "patch_MAE_ci_hi": ci(boot_patch)[1],
            "scene_MAE_pp": float(np.mean(scene_err)),
            "scene_MAE_ci_lo": ci(boot_scene)[0], "scene_MAE_ci_hi": ci(boot_scene)[1],
            "meets_5pp_scene_target": float(np.mean(scene_err)) <= 5.0,
        })

    lumas = np.array([t["luma"] for t in tiles])
    q1, q2 = np.percentile(lumas, [33.3, 66.7])
    cond_rows = []
    for t in tiles:
        t["bright"] = "dark_third" if t["luma"] <= q1 else ("mid_third" if t["luma"] <= q2 else "bright_third")
        t["shadow"] = "shadowy" if t["dark_share"] >= SHADOW_SHARE else "not_shadowy"
    for label, _, _ in configs:
        for axis in ("bright", "shadow"):
            for group in sorted({t[axis] for t in tiles}):
                sel = [t for t in tiles if t[axis] == group]
                c = {k: sum(t["cfg"][label][k] for t in sel) for k in ("tp", "fp", "fn", "tn")}
                cond_rows.append({"config": label, "condition": axis, "group": group, "tiles": len(sel),
                                  "IoU": segmentation_scores(c)["IoU"],
                                  "patch_MAE_pp": float(np.mean([abs(t["cfg"][label]["pred_cover"] - t["gt_cover"]) for t in sel]))})

    def write(path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write(out / "final_results.csv", results)
    write(out / "condition_breakdown.csv", cond_rows)
    write(out / "scene_level.csv", scene_rows)
    ci_warning = None
    if len(scenes) < MIN_SCENES_FOR_CI:
        ci_warning = (f"Only {len(scenes)} test scene(s). Scene-level bootstrap CIs are not meaningful "
                      f"below {MIN_SCENES_FOR_CI} scenes; use a larger test split before reporting them.")
    summary = {"run": str(args.run), "best_epoch": ckpt["config"].get("best_epoch"),
               "test_tiles": len(tiles), "test_scenes": len(scenes), "bootstrap_resamples": BOOTSTRAP,
               "ci_warning": ci_warning,
               "constant_train_mean_cover_pct": const_cover, "thresholds_file": str(args.thresholds)}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Test: {len(tiles)} tiles from {len(scenes)} scenes")
    for r in results:
        print(f"{r['config']:26s} IoU {r['IoU']:.3f} [{r['IoU_ci_lo']:.3f},{r['IoU_ci_hi']:.3f}]  "
              f"patch MAE {r['patch_MAE_pp']:.2f} pp  scene MAE {r['scene_MAE_pp']:.2f} pp "
              f"[{r['scene_MAE_ci_lo']:.2f},{r['scene_MAE_ci_hi']:.2f}]")
    if ci_warning:
        print("WARNING:", ci_warning)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
