"""Train a semantic segmentation model with early stopping on validation IoU/mIoU.

Supports both multi-class LandCover.ai segmentation (5 classes: Open/Grass,
Building, Woodland/Trees, Water, Road) with pretrained encoders and mixed
precision, as well as the legacy binary woodland U-Net baseline.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from greencover import CLASS_NAMES
from greencover.data import TileDataset, load_splits
from greencover.losses import bce_dice_loss, ce_dice_loss
from greencover.metrics import multiclass_confusion_matrix, multiclass_scores
from greencover.model import build_model, count_parameters, save_checkpoint
from greencover.utils import get_device, set_seed


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    total_loss, n = 0.0, 0
    use_amp = device.type == "cuda"
    if num_classes == 1:
        tp = fp = fn = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = bce_dice_loss(logits.float(), y)
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            pred = torch.sigmoid(logits.float()) >= 0.5
            truth = y >= 0.5
            tp += (pred & truth).sum().item()
            fp += (pred & ~truth).sum().item()
            fn += (~pred & truth).sum().item()
        return {
            "loss": total_loss / max(n, 1),
            "iou": tp / (tp + fp + fn + 1e-7),
            "f1": 2 * tp / (2 * tp + fp + fn + 1e-7),
            "per_class_iou": {},
        }

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            loss = ce_dice_loss(logits.float(), y, num_classes=num_classes)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        truths = y.cpu().numpy()
        cm += multiclass_confusion_matrix(preds, truths, num_classes=num_classes)

    scores = multiclass_scores(cm, class_names=CLASS_NAMES)
    return {
        "loss": total_loss / max(n, 1),
        "iou": scores["mIoU"],
        "f1": scores["mF1"],
        "pixel_acc": scores["PixelAccuracy"],
        "per_class_iou": {k: v["IoU"] for k, v in scores["per_class"].items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", default="data/tiles")
    parser.add_argument("--out", default="runs/multiclass_resnet34")
    parser.add_argument("--arch", default="unet_resnet34")
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", default="", help="Checkpoint to continue training from")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(Path(args.tiles) / "splits.json")

    imagenet_norm = args.arch != "scratch" or args.num_classes > 1
    train_ds = TileDataset(
        args.tiles, splits["train"], augment=True,
        num_classes=args.num_classes, imagenet_norm=imagenet_norm,
    )
    val_ds = TileDataset(
        args.tiles, splits["val"], augment=False,
        num_classes=args.num_classes, imagenet_norm=imagenet_norm,
    )
    loader_kwargs = dict(
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = build_model(
        arch=args.arch,
        num_classes=args.num_classes,
        pretrained=(not args.no_pretrained and not args.resume),
        base_channels=args.base_channels,
    ).to(device)
    best_iou = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        best_iou = float(ckpt.get("metrics", {}).get("val_iou", -1.0))
        print(f"Resumed weights from {args.resume} (starting best val mIoU: {best_iou:.4f})")
    print(f"Device: {device} | arch: {args.arch} | classes: {args.num_classes} | parameters: {count_parameters(model):,}")
    print(f"Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.02
    )

    config = {
        "seed": args.seed,
        "arch": args.arch,
        "num_classes": args.num_classes,
        "imagenet_norm": imagenet_norm,
        "base_channels": args.base_channels,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "augmentation": "rot90, flips, brightness/contrast/gamma/channel jitter (train only)",
        "loss": "BCE + soft Dice" if args.num_classes == 1 else "CE (label_smoothing=0.02) + Macro soft Dice",
        "tiles_dir": str(args.tiles),
        "train_scenes": splits["train"],
        "val_scenes": splits["val"],
    }
    history, best_epoch, stale = [], 0, 0
    start_epoch = 1
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(resumed["model_state_dict"])
        best_epoch = int(resumed["config"].get("best_epoch", 0))
        best_iou = float(resumed.get("metrics", {}).get("val_iou", -1.0))
        start_epoch = best_epoch + 1
        for _ in range(best_epoch):
            scheduler.step()
        print(
            f"Resumed {args.resume}: best epoch {best_epoch}, val mIoU {best_iou:.4f}. "
            f"Continuing at epoch {start_epoch}/{args.epochs}.",
            flush=True,
        )
    use_amp = device.type == "cuda"
    start = time.time()
    if start_epoch > args.epochs:
        print(f"Nothing to train: checkpoint already reached epoch {best_epoch}.")
    for epoch in range(start_epoch, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                if args.num_classes == 1:
                    loss = bce_dice_loss(logits.float(), y)
                else:
                    loss = ce_dice_loss(logits.float(), y, num_classes=args.num_classes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        val = evaluate(model, val_loader, device, args.num_classes)
        ep_sec = time.time() - ep_start
        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_loss": val["loss"],
            "val_iou": val["iou"],
            "val_f1": val["f1"],
            "lr": optimizer.param_groups[0]["lr"],
            "sec": round(ep_sec, 1),
        }
        for cname, ciou in val["per_class_iou"].items():
            row[f"iou_{cname}"] = round(ciou, 4)
        history.append(row)

        cls_str = ""
        if val["per_class_iou"]:
            cls_str = " | " + " ".join(
                f"{k.split('/')[0].strip()[:5]}={v:.3f}" for k, v in val["per_class_iou"].items()
            )
        print(
            f"Epoch {epoch:3d} ({ep_sec:4.1f}s) | train {row['train_loss']:.4f} | "
            f"val loss {row['val_loss']:.4f} | val mIoU {row['val_iou']:.4f} | "
            f"val mF1 {row['val_f1']:.4f}{cls_str}",
            flush=True,
        )

        if val["iou"] > best_iou:
            best_iou, best_epoch, stale = val["iou"], epoch, 0
            save_checkpoint(
                out / "best.pt",
                model,
                {**config, "best_epoch": epoch},
                {"val_iou": val["iou"], "val_f1": val["f1"], "per_class_iou": val["per_class_iou"]},
            )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val mIoU gain for {args.patience} epochs).")
                break

        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    if not history:
        print(f"Done. Best val mIoU {best_iou:.4f} at epoch {best_epoch}. Checkpoint: {out / 'best.pt'}")
        summary = {
            **config,
            "best_epoch": best_epoch,
            "best_val_iou": best_iou,
            "epochs_run": 0,
            "resumed_from": args.resume or None,
            "minutes": round((time.time() - start) / 60, 2),
        }
        (out / "run_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        **config,
        "best_epoch": best_epoch,
        "best_val_iou": best_iou,
        "epochs_run": len(history),
        "resumed_from_epoch": start_epoch - 1 if args.resume else 0,
        "minutes": round((time.time() - start) / 60, 2),
    }
    (out / "run_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Best val mIoU {best_iou:.4f} at epoch {best_epoch}. Checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
