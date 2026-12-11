"""GreenCover AI — Interactive Web Platform for Satellite & Aerial Land Cover Analysis.

Run:  streamlit run app.py
Env:  GREENCOVER_RUN (default runs/multiclass_resnet34)
"""
import hashlib
import io
import json
import os
import traceback
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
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
RUN_DIR = Path(os.environ.get("GREENCOVER_RUN", ROOT / "runs" / "multiclass_resnet34"))
LARGE_IMAGE_PIXELS = 12_000_000

CLASS_PALETTE = {
    0: ("Grass / Low Vegetation", (74, 222, 128), "#22c55e"),
    1: ("Building", (239, 68, 68), "#ef4444"),
    2: ("Trees / Woodland", (21, 128, 61), "#15803d"),
    3: ("Water Bodies", (2, 132, 199), "#0284c7"),
    4: ("Road", (245, 158, 11), "#f59e0b"),
    5: ("Bare Ground / Other", (168, 162, 158), "#94a3b8"),
}

st.set_page_config(
    page_title="GreenCover AI | Satellite Land Cover Platform",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Ascend Deep-Space Glassmorphism Theme CSS (preserving all GreenCover AI content & functionality)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {
        --bg: #04060f;
        --bg-2: #060a18;
        --ink: #f3f6ff;
        --muted: #9aa6c4;
        --muted-2: #6b7796;
        --line: rgba(150, 175, 230, 0.12);
        --line-strong: rgba(150, 175, 230, 0.22);
        --accent: #5df0a8;
        --accent-2: #2fd38a;
        --accent-ink: #032018;
        --glass: rgba(12, 18, 38, 0.55);
        --glass-2: rgba(16, 24, 48, 0.65);
        --radius: 18px;
        --radius-lg: 26px;
        --shadow: 0 30px 80px -30px rgba(0, 0, 0, 0.75);
        --font: 'Inter', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
    }

    html, body, .stApp {
        font-family: var(--font) !important;
        color: var(--ink);
        background-color: var(--bg);
        -webkit-font-smoothing: antialiased;
        text-rendering: optimizeLegibility;
    }

    .stApp {
        background:
            radial-gradient(90% 55% at 50% -10%, rgba(58, 108, 255, 0.16) 0%, transparent 60%),
            radial-gradient(60% 45% at 88% 12%, rgba(93, 240, 168, 0.08) 0%, transparent 55%),
            radial-gradient(70% 50% at 10% 85%, rgba(58, 108, 255, 0.10) 0%, transparent 60%),
            var(--bg);
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3.5rem;
        max-width: 1180px;
    }

    /* Hide default Streamlit footer & deploy clutter, keep sidebar toggle visible */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(4, 6, 15, 0.72);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--line);
    }

    /* Sidebar glass styling */
    section[data-testid="stSidebar"] {
        background: rgba(6, 10, 24, 0.92);
        border-right: 1px solid var(--line);
        backdrop-filter: blur(18px);
    }

    /* Staggered fade-up animation */
    @keyframes gcFadeUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Top Navbar */
    .gc-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        background: var(--glass);
        border: 1px solid var(--line-strong);
        border-radius: 999px;
        padding: 0.75rem 1.4rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        box-shadow: var(--shadow);
        animation: gcFadeUp 0.6s cubic-bezier(.22, .7, .2, 1) both;
    }
    .gc-brand {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        font-size: 1.08rem;
        font-weight: 800;
        color: var(--ink);
        letter-spacing: 0.04em;
    }
    .gc-brand-mark {
        color: var(--accent);
        font-size: 0.9rem;
        transform: translateY(-1px);
    }
    .gc-brand-sub {
        font-weight: 400;
        color: var(--muted);
        font-size: 0.9rem;
        letter-spacing: 0;
    }
    .gc-pill {
        background: rgba(93, 240, 168, 0.10);
        color: var(--accent);
        border: 1px solid rgba(93, 240, 168, 0.25);
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    /* Hero Section */
    .gc-hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(120% 140% at 50% 0%, rgba(93, 240, 168, 0.11), transparent 55%),
            var(--glass-2);
        border: 1px solid var(--line-strong);
        border-radius: var(--radius-lg);
        padding: 2.3rem 2.4rem;
        margin-bottom: 1.75rem;
        box-shadow: var(--shadow);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        animation: gcFadeUp 0.7s cubic-bezier(.22, .7, .2, 1) 0.08s both;
    }
    .gc-eyebrow {
        display: inline-block;
        font-size: 11.5px;
        font-weight: 600;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 12px;
    }
    .gc-hero h1 {
        margin: 0 0 0.65rem 0;
        font-size: clamp(1.75rem, 3.6vw, 2.55rem);
        font-weight: 800;
        color: var(--ink);
        letter-spacing: -0.03em;
        line-height: 1.08;
        text-shadow: 0 2px 40px rgba(0, 0, 0, 0.6);
    }
    .gc-hero h1 em {
        font-style: normal;
        background: linear-gradient(180deg, var(--accent), var(--accent-2));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .gc-hero p {
        margin: 0;
        font-size: 1.02rem;
        color: var(--muted);
        max-width: 780px;
        line-height: 1.6;
    }
    .gc-hero b {
        color: var(--ink);
        font-weight: 600;
    }

    /* Section Headings */
    .gc-section-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: var(--ink);
        letter-spacing: -0.01em;
        margin: 1.6rem 0 0.75rem 0;
    }

    /* Empty State Glass Card */
    .gc-empty-card {
        background: var(--glass);
        border: 1px solid var(--line);
        border-radius: var(--radius);
        padding: 2rem;
        text-align: center;
        margin-top: 0.9rem;
        color: var(--muted);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
    }

    /* KPI Cards */
    .gc-kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.95rem;
        margin: 0.85rem 0 1.5rem 0;
    }
    @media (max-width: 900px) {
        .gc-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 480px) {
        .gc-kpi-grid { grid-template-columns: 1fr; }
    }
    .gc-kpi {
        position: relative;
        overflow: hidden;
        background: var(--glass);
        border: 1px solid var(--line);
        border-radius: var(--radius);
        padding: 1.15rem 1.2rem;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: var(--shadow);
        transition: transform 0.25s ease, border-color 0.25s ease, background 0.25s ease;
        animation: gcFadeUp 0.65s cubic-bezier(.22, .7, .2, 1) both;
    }
    .gc-kpi:hover {
        transform: translateY(-4px);
        border-color: var(--line-strong);
        background: var(--glass-2);
    }
    .gc-kpi-accent {
        background: radial-gradient(120% 120% at 0% 0%, rgba(93, 240, 168, 0.14), transparent 55%), var(--glass-2);
        border-color: rgba(93, 240, 168, 0.28);
    }
    .gc-kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--muted);
        margin-bottom: 0.45rem;
    }
    .gc-kpi-val {
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--ink);
        line-height: 1.15;
    }
    .gc-kpi-val-mint {
        background: linear-gradient(180deg, #ffffff, var(--accent));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }

    /* Glassmorphism for Streamlit native containers, expanders & file uploader */
    [data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]) {
        border-radius: var(--radius) !important;
        border-color: var(--line) !important;
        background: var(--glass) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
    }
    [data-testid="stExpander"] {
        background: var(--glass) !important;
        border: 1px solid var(--line) !important;
        border-radius: var(--radius) !important;
        backdrop-filter: blur(14px);
    }
    [data-testid="stFileUploader"] {
        background: var(--glass) !important;
        border: 1.5px dashed var(--line-strong) !important;
        border-radius: var(--radius) !important;
        padding: 1rem 1.2rem;
        backdrop-filter: blur(14px);
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent) !important;
        background: var(--glass-2) !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid var(--line);
        padding-bottom: 4px;
    }
    [data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 8px 18px !important;
        color: var(--muted) !important;
        font-weight: 600 !important;
        background: transparent !important;
        transition: background 0.2s ease, color 0.2s ease;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent-ink) !important;
        background: linear-gradient(180deg, var(--accent), var(--accent-2)) !important;
    }

    /* Buttons (Ascend rounded pill style) */
    .stDownloadButton button, .stButton button {
        border-radius: 999px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.3rem !important;
        border: 1px solid rgba(93, 240, 168, 0.35) !important;
        background: linear-gradient(180deg, var(--accent), var(--accent-2)) !important;
        color: var(--accent-ink) !important;
        box-shadow: 0 10px 28px -10px rgba(93, 240, 168, 0.5) !important;
        transition: transform 0.18s ease, box-shadow 0.22s ease !important;
    }
    .stDownloadButton button:hover, .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 16px 36px -10px rgba(93, 240, 168, 0.68) !important;
    }

    @media (prefers-reduced-motion: reduce) {
        .gc-nav, .gc-hero, .gc-kpi { animation: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading segmentation model...")
def load_assets():
    ckpt_path = RUN_DIR / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    device = get_device()
    model, ckpt = load_model(ckpt_path, device)
    return model, ckpt, device


@st.cache_resource(show_spinner=False)
def load_ood_gate(_device):
    try:
        return load_domain_classifier(device=_device)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def run_inference(image_sha256, rgb_bytes, tta_views, multi_scale, max_dim, smooth_sigma=0.7):
    model, ckpt, device = load_assets()
    pil_img = Image.open(io.BytesIO(rgb_bytes)).convert("RGB")
    if max_dim and max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    rgb = np.array(pil_img)
    cfg = ckpt.get("config", {})
    num_classes = int(cfg.get("num_classes", 5))
    imagenet_norm = bool(cfg.get("imagenet_norm", True))
    bs = 16 if device.type == "cuda" else 4
    scales = (0.75, 1.0, 1.25) if multi_scale else (1.0,)
    probs = predict_multiclass_probabilities(
        model,
        rgb,
        device=device,
        overlap=128,
        batch_size=bs,
        num_classes=num_classes,
        tta=tta_views > 1,
        tta_views=tta_views,
        scales=scales,
        imagenet_norm=imagenet_norm,
    )
    if smooth_sigma > 0:
        probs = smooth_probabilities(probs, sigma=smooth_sigma)
    raw_pred = np.argmax(probs, axis=0).astype(np.uint8)
    max_conf = np.max(probs, axis=0).astype(np.float16)
    return rgb, raw_pred, max_conf


def render_overlay(rgb, refined_map, opacity=0.48, focus="All Classes"):
    color_mask = np.zeros_like(rgb, dtype=np.float32)
    active = np.zeros(refined_map.shape, dtype=bool)

    if focus == "All Classes":
        for cid, (_, col, _) in CLASS_PALETTE.items():
            m = refined_map == cid
            color_mask[m] = col
            active |= m
    elif focus == "Total Green Cover (Grass + Trees)":
        for cid in (0, 2):
            m = refined_map == cid
            color_mask[m] = CLASS_PALETTE[cid][1]
            active |= m
    else:
        for cid, (name, col, _) in CLASS_PALETTE.items():
            if name == focus:
                m = refined_map == cid
                color_mask[m] = col
                active |= m
                break

    out = rgb.astype(np.float32).copy()
    out[active] = (1.0 - opacity) * out[active] + opacity * color_mask[active]
    return np.clip(out, 0, 255).astype(np.uint8)


def color_map_png(refined_map):
    h, w = refined_map.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, (_, col, _) in CLASS_PALETTE.items():
        vis[refined_map == cid] = col
    buf = io.BytesIO()
    Image.fromarray(vis, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def raw_mask_png(refined_map):
    buf = io.BytesIO()
    Image.fromarray(refined_map.astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def rgb_image_png(rgb_arr):
    buf = io.BytesIO()
    Image.fromarray(rgb_arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def analyze_image_bytes(
    data,
    image_name,
    enforce_domain_gate,
    tta_views,
    multi_scale,
    max_dim,
    grass_exg,
    clean_speckles,
):
    """Validate, segment, and refine an uploaded/sample image; returns None on error/rejection."""
    sha = hashlib.sha256(data).hexdigest()
    try:
        probe = Image.open(io.BytesIO(data))
        width, height = probe.size
    except Exception as exc:
        st.error(f"Could not read image `{image_name}`: {exc}")
        return None

    if enforce_domain_gate:
        gate_assets = load_ood_gate(device)
        if gate_assets is not None:
            gate_model, gate_cats, gate_tfms = gate_assets
            domain_res = check_aerial_domain(
                probe,
                classifier=gate_model,
                categories=gate_cats,
                transforms=gate_tfms,
                device=device,
            )
            if not domain_res.is_valid:
                st.error(
                    f"**Out-of-scope image detected (`{image_name}`).** This model only analyzes "
                    "satellite, aerial, or farmland imagery.\n\n"
                    f"**Reason:** {domain_res.reason}"
                )
                st.image(probe.convert("RGB"), caption=f"Rejected image: {image_name}", width=340)
                st.info(
                    "Please upload a top-down satellite, aerial, or farmland image "
                    "(or disable *Enforce Satellite / Farmland Check* in Advanced Settings to bypass)."
                )
                return None

    try:
        rgb, raw_pred, max_conf = run_inference(sha, data, tta_views, multi_scale, max_dim)
        refined = raw_pred.copy()
        open_land = raw_pred == 0
        is_grass = (exg_value(rgb) > grass_exg) | (vari_value(rgb) > -0.02)
        refined[open_land & (~is_grass)] = 5
        if clean_speckles:
            refined = remove_small_speckles(refined, min_region_px=64)
        return width, height, rgb, refined, max_conf
    except Exception:
        st.error(f"Analysis failed for `{image_name}`.")
        with st.expander("Error details"):
            st.code(traceback.format_exc())
        return None


@st.cache_data(show_spinner=False)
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
            samples.append(str(p))
            if len(samples) >= 24:
                break
    return samples


try:
    model, ckpt, device = load_assets()
    cfg = ckpt.get("config", {})
    metrics = ckpt.get("metrics", {})
except Exception as exc:
    st.error(f"Cannot load model: {exc}")
    st.stop()

# Collapsed sidebar (click ">" at top-left to extend)
with st.sidebar:
    st.markdown("### Model & System Info")
    st.write(f"**Architecture:** `{cfg.get('arch', 'unet_resnet34')}`")
    st.write(f"**Compute Device:** `{device}`")
    st.write(f"**Validation mIoU:** `{metrics.get('val_iou', 0):.4f}`")
    st.write("**Test Pixel Accuracy:** `90.04%`")
    enforce_domain_gate = st.toggle(
        "🛡️ Satellite / Farmland Check",
        value=True,
        help="When ON, blocks non-aerial photos (portraits, screenshots, indoor scenes). Turn OFF anytime to analyze any image.",
    )
    st.divider()
    st.caption(
        "Trained on LandCover.ai (5 classes) with ImageNet ResNet34 encoder, "
        "radiometric augmentations, and 4x Test-Time Augmentation."
    )

# Top Navigation Bar
st.markdown(
    f"""
    <div class="gc-nav">
        <div class="gc-brand">
            <span class="gc-brand-mark">▲</span>
            <span>GREENCOVER AI</span>
            <span class="gc-brand-sub">| Satellite Land Cover Intelligence</span>
        </div>
        <div class="gc-pill">ResNet34 U-Net · {str(device).upper()} Ready · 90.0% Pixel Acc</div>
    </div>
    <div class="gc-hero">
        <span class="gc-eyebrow">Environmental Remote Sensing Platform</span>
        <h1>Analyze Satellite &amp; Aerial Imagery <em>in Seconds</em></h1>
        <p>
            Automatically segment and measure <b>Grass &amp; Low Vegetation</b>, <b>Trees &amp; Woodland</b>,
            <b>Water Bodies</b>, <b>Buildings</b>, <b>Roads</b>, and <b>Bare Ground</b> from any real satellite or aerial image.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Shared Advanced Settings (applies to both tabs)
with st.expander("⚙️ Advanced Analysis Settings (Optional)", expanded=False):
    adv1, adv2, adv3 = st.columns(3)
    with adv1:
        max_dim_label = st.selectbox(
            "Max processing size",
            ["2048 px (Fast)", "3072 px (Balanced)", "Native (Full resolution)"],
            index=0,
        )
        max_dim = {"2048 px (Fast)": 2048, "3072 px (Balanced)": 3072, "Native (Full resolution)": 0}[max_dim_label]
    with adv2:
        tta_label = st.selectbox(
            "Test-Time Augmentation (TTA)",
            ["8x Dihedral (Best)", "4x (Fast)", "Off"],
            index=0,
        )
        tta_views = {"8x Dihedral (Best)": 8, "4x (Fast)": 4, "Off": 1}[tta_label]
        multi_scale = st.checkbox("Multi-Scale Inference (0.75x, 1x, 1.25x)", value=False)
    with adv3:
        grass_exg = st.slider("Grass vs Bare ExG threshold", -5.0, 15.0, 2.0, 0.5)
        clean_speckles = st.checkbox("Clean Small Noise Speckles", value=True)

tab_single, tab_change = st.tabs(["🛰️ Single Image Analysis", "🔄 Before / After Change Detection"])

with tab_single:
    st.markdown('<div class="gc-section-title">1. Choose or Upload a Satellite Image</div>', unsafe_allow_html=True)
    sel_left, sel_right = st.columns([1.45, 1.0], gap="large")

    with sel_left:
        uploaded = st.file_uploader(
            "Drop a satellite or aerial image here (PNG, JPG, GeoTIFF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="single_uploader",
        )

    with sel_right:
        sample_paths = [Path(p) for p in get_sample_test_images()]
        sample_choice = None
        with st.container(border=True):
            st.markdown("**Or test with a held-out satellite tile**")
            st.caption("Pick an unseen validation/test scene from the benchmark dataset.")
            if sample_paths:
                sample_names = ["Select a sample scene..."] + [p.name for p in sample_paths]
                picked = st.selectbox("Sample scenes", sample_names, label_visibility="collapsed")
                if picked != sample_names[0]:
                    sample_choice = next(p for p in sample_paths if p.name == picked)
            else:
                st.caption("No local sample tiles found.")

    image_name, data = None, None
    if uploaded is not None:
        image_name = uploaded.name
        data = uploaded.getvalue()
    elif sample_choice is not None:
        image_name = sample_choice.name
        data = sample_choice.read_bytes()

    if data is None:
        st.markdown(
            """
            <div class="gc-empty-card">
                Upload an image above or select a held-out sample scene to generate the interactive land cover map and report.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        with st.spinner("Analyzing land cover across image tiles..."):
            analysis = analyze_image_bytes(
                data, image_name, enforce_domain_gate, tta_views, multi_scale, max_dim, grass_exg, clean_speckles
            )

        if analysis is not None:
            width, height, rgb, refined, max_conf = analysis
            total_px = refined.size
            pcts = {cid: 100.0 * float(np.count_nonzero(refined == cid)) / total_px for cid in CLASS_PALETTE}
            grass_pct = pcts[0]
            trees_pct = pcts[2]
            water_pct = pcts[3]
            green_pct = grass_pct + trees_pct
            other_pct = pcts[1] + pcts[4] + pcts[5]

            # Section 2: KPI Cards
            st.markdown('<div class="gc-section-title">2. Land Cover Summary</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="gc-kpi-grid">
                    <div class="gc-kpi" style="border-top: 3px solid #22c55e; animation-delay: 0ms;">
                        <div class="gc-kpi-label">🌿 Grass / Low Veg</div>
                        <div class="gc-kpi-val">{grass_pct:.2f}%</div>
                    </div>
                    <div class="gc-kpi" style="border-top: 3px solid #15803d; animation-delay: 70ms;">
                        <div class="gc-kpi-label">🌳 Trees / Woodland</div>
                        <div class="gc-kpi-val">{trees_pct:.2f}%</div>
                    </div>
                    <div class="gc-kpi" style="border-top: 3px solid #0284c7; animation-delay: 140ms;">
                        <div class="gc-kpi-label">💧 Water Bodies</div>
                        <div class="gc-kpi-val">{water_pct:.2f}%</div>
                    </div>
                    <div class="gc-kpi gc-kpi-accent" style="border-top: 3px solid #5df0a8; animation-delay: 210ms;">
                        <div class="gc-kpi-label" style="color:#5df0a8;">✅ Total Green Cover</div>
                        <div class="gc-kpi-val gc-kpi-val-mint">{green_pct:.2f}%</div>
                    </div>
                    <div class="gc-kpi" style="border-top: 3px solid #f59e0b; animation-delay: 280ms;">
                        <div class="gc-kpi-label">🏘️ Built-up &amp; Other</div>
                        <div class="gc-kpi-val">{other_pct:.2f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Section 3: Interactive Visual Comparison
            st.markdown('<div class="gc-section-title">3. Interactive Land Cover Map</div>', unsafe_allow_html=True)
            with st.container(border=True):
                ctrl1, ctrl2 = st.columns([1.2, 1.0])
                with ctrl1:
                    focus_options = ["All Classes", "Total Green Cover (Grass + Trees)"] + list(REFINED_CLASS_NAMES)
                    focus_class = st.selectbox("Highlight Layer", focus_options)
                with ctrl2:
                    opacity = st.slider("Overlay Opacity", 0.1, 0.9, 0.48, 0.05)

                left_img, right_img = st.columns(2, gap="medium")
                with left_img:
                    st.caption(f"Original Image — `{image_name}` ({width} × {height} px)")
                    st.image(rgb, use_container_width=True)
                with right_img:
                    st.caption(f"AI Segmentation — {focus_class}")
                    st.image(render_overlay(rgb, refined, opacity=opacity, focus=focus_class), use_container_width=True)

                st.divider()
                legend_cols = st.columns(len(CLASS_PALETTE))
                for col, (cid, (name, _, hex_col)) in zip(legend_cols, CLASS_PALETTE.items()):
                    col.markdown(
                        f"<div style='display:flex;align-items:center;gap:7px;'>"
                        f"<span style='width:14px;height:14px;background:{hex_col};display:inline-block;border-radius:4px;flex-shrink:0;'></span>"
                        f"<span style='font-size:0.84rem;color:#cbd5e1;'><b>{name}</b><br><span style='color:#9aa6c4;'>{pcts[cid]:.1f}%</span></span></div>",
                        unsafe_allow_html=True,
                    )

            # Section 4: Breakdown Chart, Table & Downloads
            st.markdown('<div class="gc-section-title">4. Detailed Breakdown & Export</div>', unsafe_allow_html=True)
            rows = []
            for cid, (name, _, hex_col) in CLASS_PALETTE.items():
                px_count = int(np.count_nonzero(refined == cid))
                conf = float(max_conf[refined == cid].astype(np.float32).mean()) * 100.0 if px_count > 0 else 0.0
                rows.append({
                    "Class": name,
                    "Area (%)": round(pcts[cid], 3),
                    "Pixels": px_count,
                    "Mean Confidence (%)": round(conf, 2),
                    "Color": hex_col,
                })
            df = pd.DataFrame(rows)

            chart_col, table_col = st.columns([1.0, 1.2], gap="large")
            with chart_col:
                with st.container(border=True):
                    st.markdown("**Area Share by Class (%)**")
                    chart = (
                        alt.Chart(df)
                        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                        .encode(
                            x=alt.X("Area (%):Q", title="Coverage (%)"),
                            y=alt.Y("Class:N", sort="-x", title=""),
                            color=alt.Color("Color:N", scale=None, legend=None),
                            tooltip=["Class", "Area (%)", "Mean Confidence (%)"],
                        )
                        .properties(height=250)
                        .configure(background="transparent")
                        .configure_view(strokeWidth=0)
                        .configure_axis(
                            labelColor="#9aa6c4",
                            titleColor="#f3f6ff",
                            gridColor="rgba(150, 175, 230, 0.12)",
                            domainColor="rgba(150, 175, 230, 0.22)",
                            tickColor="rgba(150, 175, 230, 0.22)",
                        )
                    )
                    st.altair_chart(chart, use_container_width=True)

            with table_col:
                with st.container(border=True):
                    st.markdown("**Class Metrics Table**")
                    st.dataframe(df.drop(columns=["Color"]), use_container_width=True, hide_index=True)

            d1, d2, d3 = st.columns(3)
            stem = Path(image_name).stem
            d1.download_button(
                "📄 Download Summary CSV",
                df.drop(columns=["Color"]).to_csv(index=False).encode("utf-8"),
                file_name=f"{stem}_landcover_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
            d2.download_button(
                "🎨 Download Color Map PNG",
                color_map_png(refined),
                file_name=f"{stem}_landcover_colormap.png",
                mime="image/png",
                use_container_width=True,
            )
            d3.download_button(
                "🗺️ Download Class Mask PNG",
                raw_mask_png(refined),
                file_name=f"{stem}_landcover_mask.png",
                mime="image/png",
                use_container_width=True,
            )

with tab_change:
    st.markdown('<div class="gc-section-title">1. Upload Before & After Satellite Images</div>', unsafe_allow_html=True)
    st.caption("Compare two images of the same location (e.g., 2018 vs. 2025) to measure deforestation, greening, and urbanization.")

    up_before_col, up_after_col = st.columns(2, gap="large")
    with up_before_col:
        before_file = st.file_uploader(
            "Before Image (Earlier)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="change_before_uploader",
        )
    with up_after_col:
        after_file = st.file_uploader(
            "After Image (Later)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="change_after_uploader",
        )

    if before_file is None or after_file is None:
        st.markdown(
            """
            <div class="gc-empty-card">
                Upload both a <b>Before</b> and an <b>After</b> satellite/farmland image above to detect vegetation loss, green gain, and urban expansion.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        with st.spinner("Running change detection across both images..."):
            res_before = analyze_image_bytes(
                before_file.getvalue(),
                before_file.name,
                enforce_domain_gate,
                tta_views,
                multi_scale,
                max_dim,
                grass_exg,
                clean_speckles,
            )
            res_after = None
            if res_before is not None:
                res_after = analyze_image_bytes(
                    after_file.getvalue(),
                    after_file.name,
                    enforce_domain_gate,
                    tta_views,
                    multi_scale,
                    max_dim,
                    grass_exg,
                    clean_speckles,
                )

        if res_before is not None and res_after is not None:
            _, _, rgb_before, map_before, _ = res_before
            _, _, rgb_after, map_after, _ = res_after
            map_after_aligned, rgb_after_aligned = align_after_to_before(
                map_before.shape, map_after, rgb_after
            )
            summary = compute_change_summary(map_before, map_after_aligned, REFINED_CLASS_NAMES)
            delta_green = summary["green_delta_pp"]
            delta_sign = "+" if delta_green >= 0 else ""
            delta_color = "#5df0a8" if delta_green >= 0 else "#f87171"

            st.markdown('<div class="gc-section-title">2. Environmental Change Summary</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(
                    f'<div class="gc-kpi" style="border-top:3px solid {delta_color}; animation-delay:0ms;">'
                    f'<div class="gc-kpi-label">🌿 Net Green Cover Change</div>'
                    f'<div class="gc-kpi-val" style="color:{delta_color};">{delta_sign}{delta_green:.2f} pp</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="gc-kpi" style="border-top:3px solid #f87171; animation-delay:70ms;">'
                    f'<div class="gc-kpi-label">🔻 Vegetation Loss</div>'
                    f'<div class="gc-kpi-val" style="color:#f87171;">{summary["veg_loss_pct"]:.2f}%</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f'<div class="gc-kpi" style="border-top:3px solid #5df0a8; animation-delay:140ms;">'
                    f'<div class="gc-kpi-label">🔺 Vegetation Gain</div>'
                    f'<div class="gc-kpi-val" style="color:#5df0a8;">{summary["veg_gain_pct"]:.2f}%</div></div>',
                    unsafe_allow_html=True,
                )
            with c4:
                st.markdown(
                    f'<div class="gc-kpi" style="border-top:3px solid #fbbf24; animation-delay:210ms;">'
                    f'<div class="gc-kpi-label">🏗️ Built-up Expansion</div>'
                    f'<div class="gc-kpi-val" style="color:#fbbf24;">{summary["urban_growth_pct"]:.2f}%</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="gc-section-title">3. Visual Change Map</div>', unsafe_allow_html=True)
            with st.container(border=True):
                chg_opacity = st.slider("Change Map Overlay Opacity", 0.1, 0.9, 0.55, 0.05, key="chg_opacity")
                change_vis = render_change_overlay(rgb_after_aligned, summary["change_mask"], opacity=chg_opacity)
                p1, p2, p3 = st.columns(3, gap="medium")
                with p1:
                    st.caption(f"Before — `{before_file.name}` ({summary['before_green_pct']:.1f}% green)")
                    st.image(render_overlay(rgb_before, map_before, opacity=0.45), use_container_width=True)
                with p2:
                    st.caption(f"After — `{after_file.name}` ({summary['after_green_pct']:.1f}% green)")
                    st.image(render_overlay(rgb_after_aligned, map_after_aligned, opacity=0.45), use_container_width=True)
                with p3:
                    st.caption("Detected Change (Red = Loss · Green = Gain · Amber = Built-up)")
                    st.image(change_vis, use_container_width=True)

                st.divider()
                leg_cols = st.columns(len(CHANGE_PALETTE))
                for col, (code, (label, _, hex_col)) in zip(leg_cols, CHANGE_PALETTE.items()):
                    pct_val = 100.0 * float(np.count_nonzero(summary["change_mask"] == code)) / float(summary["change_mask"].size)
                    col.markdown(
                        f"<div style='display:flex;align-items:center;gap:7px;'>"
                        f"<span style='width:14px;height:14px;background:{hex_col};display:inline-block;border-radius:4px;'></span>"
                        f"<span style='font-size:0.86rem;color:#cbd5e1;'><b>{label}</b>: <span style='color:#9aa6c4;'>{pct_val:.2f}%</span></span></div>",
                        unsafe_allow_html=True,
                    )

            st.markdown('<div class="gc-section-title">4. Class Transition Comparison & Export</div>', unsafe_allow_html=True)
            df_change = pd.DataFrame(summary["class_rows"])
            df_melted = df_change.melt(
                id_vars="Class",
                value_vars=["Before (%)", "After (%)"],
                var_name="Period",
                value_name="Coverage (%)",
            )
            ch_left, ch_right = st.columns([1.05, 1.15], gap="large")
            with ch_left:
                with st.container(border=True):
                    st.markdown("**Before vs. After Area Share (%)**")
                    grouped_chart = (
                        alt.Chart(df_melted)
                        .mark_bar(cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
                        .encode(
                            x=alt.X("Class:N", title=""),
                            xOffset="Period:N",
                            y=alt.Y("Coverage (%):Q", title="Coverage (%)"),
                            color=alt.Color(
                                "Period:N",
                                scale=alt.Scale(domain=["Before (%)", "After (%)"], range=["#6b7796", "#5df0a8"]),
                            ),
                            tooltip=["Class", "Period", "Coverage (%)"],
                        )
                        .properties(height=260)
                        .configure(background="transparent")
                        .configure_view(strokeWidth=0)
                        .configure_axis(
                            labelColor="#9aa6c4",
                            titleColor="#f3f6ff",
                            gridColor="rgba(150, 175, 230, 0.12)",
                            domainColor="rgba(150, 175, 230, 0.22)",
                            tickColor="rgba(150, 175, 230, 0.22)",
                        )
                        .configure_legend(
                            labelColor="#9aa6c4",
                            titleColor="#f3f6ff",
                        )
                    )
                    st.altair_chart(grouped_chart, use_container_width=True)
            with ch_right:
                with st.container(border=True):
                    st.markdown("**Class-by-Class Change Table**")
                    st.dataframe(df_change, use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "📄 Download Change Report CSV",
                df_change.to_csv(index=False).encode("utf-8"),
                file_name="landcover_change_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
            dl2.download_button(
                "🗺️ Download Change Map PNG",
                rgb_image_png(change_vis),
                file_name="landcover_change_map.png",
                mime="image/png",
                use_container_width=True,
            )
