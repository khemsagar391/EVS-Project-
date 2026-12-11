"""Web server for the Ascend-styled GreenCover AI frontend.

Uses Python's stdlib ThreadingHTTPServer and calls the existing `greencover`
backend modules directly without modifying any model, inference, or ML logic.

Run:
    python web_app.py
Then open http://localhost:8000
"""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import traceback

import numpy as np
from PIL import Image

from greencover.change import (
    CHANGE_PALETTE,
    align_after_to_before,
    compute_change_summary,
    render_change_overlay,
)
from greencover.indices import exg_value, vari_value
from greencover.inference import (
    REFINED_CLASS_NAMES,
    predict_multiclass_probabilities,
    remove_small_speckles,
    smooth_probabilities,
)
from greencover.model import load_model
from greencover.ood import check_aerial_domain, load_domain_classifier
from greencover.utils import get_device

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
RUN_DIR = Path(os.environ.get("GREENCOVER_RUN", ROOT / "runs" / "multiclass_resnet34"))

CLASS_PALETTE = {
    0: ("Grass / Low Vegetation", (74, 222, 128), "#22c55e"),
    1: ("Building", (239, 68, 68), "#ef4444"),
    2: ("Trees / Woodland", (21, 128, 61), "#15803d"),
    5: ("Bare Ground / Other", (168, 162, 158), "#94a3b8"),
}

_STATE = {
    "device": None,
    "model": None,
    "ckpt": None,
    "ood": None,
}


def get_backend_assets():
    if _STATE["model"] is None:
        ckpt_path = RUN_DIR / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        device = get_device()
        model, ckpt = load_model(ckpt_path, device)
        _STATE["device"] = device
        _STATE["model"] = model
        _STATE["ckpt"] = ckpt
    return _STATE["model"], _STATE["ckpt"], _STATE["device"]


def get_ood_assets(device):
    if _STATE["ood"] is None:
        try:
            _STATE["ood"] = load_domain_classifier(device=device)
        except Exception:
            _STATE["ood"] = False
    return None if _STATE["ood"] is False else _STATE["ood"]


def get_sample_test_images():
    splits_path = ROOT / "data" / "tiles" / "splits.json"
    tiles_dir = ROOT / "data" / "tiles" / "images"
    if not splits_path.exists() or not tiles_dir.exists():
        return []
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_scenes = set(splits.get("test", []))
    samples = []
    for p in sorted(tiles_dir.glob("*.png")):
        scene = p.stem.rsplit("_", 2)[0]
        if scene in test_scenes:
            samples.append(p.name)
            if len(samples) >= 24:
                break
    return samples


def _b64_png(arr, mode="RGB"):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_image(data_url_or_b64):
    if "," in data_url_or_b64:
        data_url_or_b64 = data_url_or_b64.split(",", 1)[1]
    return base64.b64decode(data_url_or_b64)


def _render_overlay(rgb, refined_map, opacity=0.48):
    color_mask = np.zeros_like(rgb, dtype=np.float32)
    active = np.zeros(refined_map.shape, dtype=bool)
    for cid, (_, col, _) in CLASS_PALETTE.items():
        m = refined_map == cid
        color_mask[m] = col
        active |= m
    out = rgb.astype(np.float32).copy()
    out[active] = (1.0 - opacity) * out[active] + opacity * color_mask[active]
    return np.clip(out, 0, 255).astype(np.uint8)


def _color_map_rgb(refined_map):
    h, w = refined_map.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, (_, col, _) in CLASS_PALETTE.items():
        vis[refined_map == cid] = col
    return vis


def _run_pipeline_on_bytes(raw_bytes, image_name, params):
    model, ckpt, device = get_backend_assets()
    probe = Image.open(io.BytesIO(raw_bytes))
    orig_w, orig_h = probe.size

    if params.get("enforceDomainGate", True):
        gate_assets = get_ood_assets(device)
        if gate_assets is not None:
            gate_model, gate_cats, gate_tfms = gate_assets
            res = check_aerial_domain(
                probe,
                classifier=gate_model,
                categories=gate_cats,
                transforms=gate_tfms,
                device=device,
            )
            if not res.is_valid:
                return {
                    "rejected": True,
                    "imageName": image_name,
                    "reason": res.reason,
                    "previewPng": _b64_png(np.array(probe.convert("RGB"))),
                }

    max_dim = int(params.get("maxDim", 2048))
    tta_views = int(params.get("ttaViews", 8))
    multi_scale = bool(params.get("multiScale", False))
    grass_exg = float(params.get("grassExg", 2.0))
    clean_speckles = bool(params.get("cleanSpeckles", True))

    pil_img = probe.convert("RGB")
    if max_dim and max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    rgb = np.array(pil_img)

    cfg = ckpt.get("config", {})
    num_classes = int(cfg.get("num_classes", 5))
    imagenet_norm = bool(cfg.get("imagenet_norm", True))
    bs = 16 if device.type == "cuda" else 4
    scales = (0.75, 1.0, 1.25) if multi_scale else (1.0,)

    overlap = 64 if tta_views <= 4 else 128
    probs = predict_multiclass_probabilities(
        model,
        rgb,
        device=device,
        overlap=overlap,
        batch_size=bs,
        num_classes=num_classes,
        tta=tta_views > 1,
        tta_views=tta_views,
        scales=scales,
        imagenet_norm=imagenet_norm,
    )
    probs = smooth_probabilities(probs, sigma=0.7)
    raw_pred = np.argmax(probs, axis=0).astype(np.uint8)
    max_conf = np.max(probs, axis=0).astype(np.float32)

    refined = raw_pred.copy()
    open_land = raw_pred == 0
    is_grass = (exg_value(rgb) > grass_exg) | (vari_value(rgb) > -0.02)
    refined[open_land & (~is_grass)] = 5
    # Merge Water Bodies (3) and Road (4) into Bare Ground / Other (5)
    refined[(refined == 3) | (refined == 4)] = 5
    if clean_speckles:
        refined = remove_small_speckles(refined, min_region_px=64)

    return {
        "rejected": False,
        "imageName": image_name,
        "width": orig_w,
        "height": orig_h,
        "rgb": rgb,
        "refined": refined,
        "max_conf": max_conf,
    }


class GreenCoverHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(WEB_DIR / "index.html")
            return

        if self.path == "/api/info":
            try:
                _, ckpt, device = get_backend_assets()
                cfg = ckpt.get("config", {})
                metrics = ckpt.get("metrics", {})
                self._send_json(
                    {
                        "arch": cfg.get("arch", "unet_resnet34"),
                        "device": str(device),
                        "valIou": round(float(metrics.get("val_iou", 0.0)), 4),
                        "testPixelAcc": "90.04%",
                        "samples": get_sample_test_images(),
                        "classes": [
                            {"id": cid, "name": name, "rgb": list(rgb), "hex": hx}
                            for cid, (name, rgb, hx) in CLASS_PALETTE.items()
                        ],
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid request body: {exc}"}, status=400)
            return

        if self.path == "/api/analyze":
            try:
                sample_name = payload.get("sampleName")
                if sample_name:
                    tile_path = (ROOT / "data" / "tiles" / "images" / Path(sample_name).name).resolve()
                    if not tile_path.exists():
                        self._send_json({"error": f"Sample tile not found: {sample_name}"}, status=404)
                        return
                    img_bytes = tile_path.read_bytes()
                    img_name = tile_path.name
                elif payload.get("imageBase64"):
                    img_bytes = _decode_b64_image(payload["imageBase64"])
                    img_name = payload.get("imageName", "uploaded.png")
                else:
                    self._send_json({"error": "No image provided."}, status=400)
                    return

                res = _run_pipeline_on_bytes(img_bytes, img_name, payload)
                if res["rejected"]:
                    self._send_json(res)
                    return

                rgb = res["rgb"]
                refined = res["refined"]
                max_conf = res["max_conf"]
                total_px = refined.size
                pcts = {cid: 100.0 * float(np.count_nonzero(refined == cid)) / total_px for cid in CLASS_PALETTE}

                rows = []
                for cid, (name, _, hx) in CLASS_PALETTE.items():
                    px_count = int(np.count_nonzero(refined == cid))
                    conf = float(max_conf[refined == cid].mean()) * 100.0 if px_count > 0 else 0.0
                    rows.append(
                        {
                            "id": cid,
                            "Class": name,
                            "Area (%)": round(pcts[cid], 3),
                            "Pixels": px_count,
                            "Mean Confidence (%)": round(conf, 2),
                            "Color": hx,
                        }
                    )

                self._send_json(
                    {
                        "rejected": False,
                        "imageName": res["imageName"],
                        "width": res["width"],
                        "height": res["height"],
                        "procWidth": int(rgb.shape[1]),
                        "procHeight": int(rgb.shape[0]),
                        "grassPct": round(pcts[0], 2),
                        "treesPct": round(pcts[2], 2),
                        "greenPct": round(pcts[0] + pcts[2], 2),
                        "otherPct": round(pcts[1] + pcts[5], 2),
                        "rows": rows,
                        "originalPng": _b64_png(rgb, "RGB"),
                        "colorMapPng": _b64_png(_color_map_rgb(refined), "RGB"),
                        "rawMaskPng": _b64_png(refined, "L"),
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc), "trace": traceback.format_exc()}, status=500)
            return

        if self.path == "/api/change":
            try:
                if not payload.get("beforeBase64") or not payload.get("afterBase64"):
                    self._send_json({"error": "Both Before and After images are required."}, status=400)
                    return

                before_bytes = _decode_b64_image(payload["beforeBase64"])
                after_bytes = _decode_b64_image(payload["afterBase64"])
                res_b = _run_pipeline_on_bytes(before_bytes, payload.get("beforeName", "before.png"), payload)
                if res_b["rejected"]:
                    self._send_json(res_b)
                    return
                res_a = _run_pipeline_on_bytes(after_bytes, payload.get("afterName", "after.png"), payload)
                if res_a["rejected"]:
                    self._send_json(res_a)
                    return

                rgb_b, map_b = res_b["rgb"], res_b["refined"]
                rgb_a, map_a = res_a["rgb"], res_a["refined"]
                map_a_aligned, rgb_a_aligned = align_after_to_before(map_b.shape, map_a, rgb_a)
                summary = compute_change_summary(map_b, map_a_aligned, REFINED_CLASS_NAMES)

                change_mask = summary["change_mask"]
                legend = []
                for code, (label, _, hx) in CHANGE_PALETTE.items():
                    pct_val = 100.0 * float(np.count_nonzero(change_mask == code)) / float(change_mask.size)
                    legend.append({"code": code, "label": label, "hex": hx, "pct": round(pct_val, 2)})

                active_class_names = {name for name, _, _ in CLASS_PALETTE.values()}
                filtered_change_rows = [r for r in summary["class_rows"] if r["Class"] in active_class_names]

                self._send_json(
                    {
                        "rejected": False,
                        "beforeName": res_b["imageName"],
                        "afterName": res_a["imageName"],
                        "beforeGreenPct": round(summary["before_green_pct"], 2),
                        "afterGreenPct": round(summary["after_green_pct"], 2),
                        "greenDeltaPp": round(summary["green_delta_pp"], 2),
                        "vegLossPct": round(summary["veg_loss_pct"], 2),
                        "vegGainPct": round(summary["veg_gain_pct"], 2),
                        "urbanGrowthPct": round(summary["urban_growth_pct"], 2),
                        "classRows": filtered_change_rows,
                        "legend": legend,
                        "beforeOverlayPng": _b64_png(_render_overlay(rgb_b, map_b, 0.45), "RGB"),
                        "afterOverlayPng": _b64_png(_render_overlay(rgb_a_aligned, map_a_aligned, 0.45), "RGB"),
                        "afterAlignedPng": _b64_png(rgb_a_aligned, "RGB"),
                        "changeMaskPng": _b64_png(change_mask, "L"),
                        "changeOverlayPng": _b64_png(render_change_overlay(rgb_a_aligned, change_mask, 0.55), "RGB"),
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc), "trace": traceback.format_exc()}, status=500)
            return

        self.send_error(404, "Not found")


def main():
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), GreenCoverHandler)
    print(f"GreenCover AI (Ascend Edition) running at http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
