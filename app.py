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

from greencover.indices import exg_value, vari_value
from greencover.inference import REFINED_CLASS_NAMES, predict_multiclass_probabilities
from greencover.model import load_model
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

# Light, calming botanical & sky theme CSS
st.markdown(
    """
    <style>
    :root {
        --bg-page: #f5f8f6;
        --bg-card: #ffffff;
        --text-main: #1e293b;
        --text-muted: #64748b;
        --accent-green: #15803d;
        --accent-sky: #0284c7;
        --border-soft: #e2e8f0;
    }
    .stApp {
        background-color: var(--bg-page);
        color: var(--text-main);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }
    /* Hide default Streamlit footer & deploy clutter, keep sidebar toggle visible */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(245, 248, 246, 0.85);
        backdrop-filter: blur(8px);
    }
    /* Top Navbar */
    .gc-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #ffffff;
        border: 1px solid var(--border-soft);
        border-radius: 16px;
        padding: 0.9rem 1.4rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .gc-brand {
        font-size: 1.2rem;
        font-weight: 700;
        color: #14532d;
        letter-spacing: -0.01em;
    }
    .gc-pill {
        background: #ecfdf5;
        color: #166534;
        border: 1px solid #bbf7d0;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    /* Hero Section */
    .gc-hero {
        background: linear-gradient(135deg, #ecfdf5 0%, #eff6ff 55%, #f8fafc 100%);
        border: 1px solid #d1fae5;
        border-radius: 20px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
    }
    .gc-hero h1 {
        margin: 0 0 0.45rem 0;
        font-size: 2.05rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
    }
    .gc-hero p {
        margin: 0;
        font-size: 1.02rem;
        color: #475569;
        max-width: 780px;
        line-height: 1.55;
    }
    /* Upload & Selection Card */
    .gc-section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin: 1.4rem 0 0.6rem 0;
    }
    /* KPI Cards */
    .gc-kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.75rem 0 1.4rem 0;
    }
    @media (max-width: 900px) {
        .gc-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .gc-kpi {
        background: #ffffff;
        border: 1px solid var(--border-soft);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .gc-kpi-label {
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--text-muted);
        margin-bottom: 0.35rem;
    }
    .gc-kpi-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
    }
    /* Styled File Uploader */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        transition: border-color 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #16a34a;
    }
    /* Buttons */
    .stDownloadButton button, .stButton button {
        border-radius: 10px;
        font-weight: 600;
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


@st.cache_data(show_spinner=False)
def run_inference(image_sha256, rgb_bytes, use_tta, max_dim):
    model, ckpt, device = load_assets()
    pil_img = Image.open(io.BytesIO(rgb_bytes)).convert("RGB")
    if max_dim and max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    rgb = np.array(pil_img)
    cfg = ckpt.get("config", {})
    num_classes = int(cfg.get("num_classes", 5))
    imagenet_norm = bool(cfg.get("imagenet_norm", True))
    bs = 16 if device.type == "cuda" else 4
    probs = predict_multiclass_probabilities(
        model,
        rgb,
        device=device,
        overlap=64,
        batch_size=bs,
        num_classes=num_classes,
        tta=use_tta,
        imagenet_norm=imagenet_norm,
    )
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
    st.divider()
    st.caption(
        "Trained on LandCover.ai (5 classes) with ImageNet ResNet34 encoder, "
        "radiometric augmentations, and 4x Test-Time Augmentation."
    )

# Top Navigation Bar
st.markdown(
    f"""
    <div class="gc-nav">
        <div class="gc-brand">🌿 GreenCover AI <span style="font-weight:400;color:#64748b;font-size:0.95rem;">| Satellite Land Cover Intelligence</span></div>
        <div class="gc-pill">ResNet34 U-Net · {str(device).upper()} Ready · 90.0% Pixel Acc</div>
    </div>
    <div class="gc-hero">
        <h1>Analyze Satellite & Aerial Imagery in Seconds</h1>
        <p>
            Automatically segment and measure <b>Grass & Low Vegetation</b>, <b>Trees & Woodland</b>,
            <b>Water Bodies</b>, <b>Buildings</b>, <b>Roads</b>, and <b>Bare Ground</b> from any real satellite or aerial image.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Interactive Image Selection Space (Main Page)
st.markdown('<div class="gc-section-title">1. Choose or Upload a Satellite Image</div>', unsafe_allow_html=True)
sel_left, sel_right = st.columns([1.45, 1.0], gap="large")

with sel_left:
    uploaded = st.file_uploader(
        "Drop a satellite or aerial image here (PNG, JPG, GeoTIFF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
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

# Hidden-by-default Advanced Settings (click to expand)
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
        use_tta = st.checkbox("High-Accuracy 4x TTA", value=True)
    with adv3:
        grass_exg = st.slider("Grass vs Bare ExG threshold", -5.0, 15.0, 2.0, 0.5)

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
        <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:1.8rem;text-align:center;margin-top:0.8rem;color:#64748b;">
            Upload an image above or select a held-out sample scene to generate the interactive land cover map and report.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

sha = hashlib.sha256(data).hexdigest()
try:
    probe = Image.open(io.BytesIO(data))
    width, height = probe.size
except Exception as exc:
    st.error(f"Could not read image: {exc}")
    st.stop()

with st.spinner("Analyzing land cover across image tiles..."):
    try:
        rgb, raw_pred, max_conf = run_inference(sha, data, use_tta, max_dim)
        refined = raw_pred.copy()
        open_land = raw_pred == 0
        is_grass = (exg_value(rgb) > grass_exg) | (vari_value(rgb) > -0.02)
        refined[open_land & (~is_grass)] = 5
    except Exception:
        st.error("Analysis failed.")
        with st.expander("Error details"):
            st.code(traceback.format_exc())
        st.stop()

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
        <div class="gc-kpi" style="border-top: 4px solid #22c55e;">
            <div class="gc-kpi-label">🌿 Grass / Low Veg</div>
            <div class="gc-kpi-val">{grass_pct:.2f}%</div>
        </div>
        <div class="gc-kpi" style="border-top: 4px solid #15803d;">
            <div class="gc-kpi-label">🌳 Trees / Woodland</div>
            <div class="gc-kpi-val">{trees_pct:.2f}%</div>
        </div>
        <div class="gc-kpi" style="border-top: 4px solid #0284c7;">
            <div class="gc-kpi-label">💧 Water Bodies</div>
            <div class="gc-kpi-val">{water_pct:.2f}%</div>
        </div>
        <div class="gc-kpi" style="border-top: 4px solid #16a34a; background:#f0fdf4;">
            <div class="gc-kpi-label">✅ Total Green Cover</div>
            <div class="gc-kpi-val" style="color:#166534;">{green_pct:.2f}%</div>
        </div>
        <div class="gc-kpi" style="border-top: 4px solid #f59e0b;">
            <div class="gc-kpi-label">🏘️ Built-up & Other</div>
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
            f"<span style='font-size:0.84rem;color:#334155;'><b>{name}</b><br>{pcts[cid]:.1f}%</span></div>",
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
