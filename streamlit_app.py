import base64
from datetime import datetime, timezone
import html
import inspect
import io
import json
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

from app import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    apply_cloak,
    compute_privacy_score,
    compute_psnr,
    compute_ssim,
    detect_facial_landmarks,
    extract_embedding,
    generate_sample_portrait,
    get_exif_diff,
    inspect_exif,
    jpeg_roundtrip,
    measure_compressed_match,
    run_haar_verification,
    to_data_url,
)

st.set_page_config(
    page_title="CloakPixel AI — Adversarial Privacy Shield",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUPPORTS_STEPS = "steps" in inspect.signature(apply_cloak).parameters

CUSTOM_CSS = """
<style>
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

[data-testid="stAppViewContainer"] {
  background-color: #0c0c0c;
  background-image: none;
  color: #f4f4f5;
}

div.block-container {
  max-width: 1440px;
  padding-top: 0.75rem;
  padding-bottom: 2.5rem;
}

.cp-topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  padding: 16px 24px;
  margin-bottom: 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
  background: rgba(12, 12, 12, 0.94);
}

.cp-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  font-family: Impact, "Arial Narrow", Haettenschweiler, sans-serif;
  font-size: 1.35rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #f4f4f5;
}

.cp-diamond {
  display: inline-block;
  width: 11px;
  height: 11px;
  border: 2px solid #10b981;
  transform: rotate(45deg);
}

.cp-nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 24px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  color: #71717a;
}

.cp-nav-cta {
  padding: 10px 18px;
  background: #10b981;
  color: #03170e;
  font-weight: 800;
  letter-spacing: 0.12em;
}

.cp-hero {
  padding: 34px 24px 26px;
  text-align: center;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}

.cp-eyebrow {
  color: #10b981;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  letter-spacing: 0.28em;
  text-transform: uppercase;
}

.cp-hero-title {
  margin: 12px 0 10px;
  color: #f4f4f5;
  font-family: Impact, "Arial Narrow", Haettenschweiler, sans-serif;
  font-size: clamp(2.4rem, 5vw, 4.1rem);
  font-weight: 400;
  line-height: 1.02;
  letter-spacing: 0.03em;
  text-transform: uppercase;
}

.cp-hero-sub {
  max-width: 660px;
  margin: 0 auto;
  color: #71717a;
  font-size: 0.92rem;
  line-height: 1.55;
}

.cp-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
  background: #0c0c0c;
}

.cp-stat {
  padding: 28px 26px;
  border-right: 1px solid rgba(255, 255, 255, 0.09);
}

.cp-stat:last-child { border-right: 0; }

.cp-stat strong {
  display: block;
  font-family: Impact, "Arial Narrow", Haettenschweiler, sans-serif;
  font-size: clamp(2rem, 3.2vw, 3.1rem);
  font-weight: 400;
  line-height: 1;
  color: #f4f4f5;
  font-variant-numeric: tabular-nums;
}

.cp-stat span {
  display: block;
  margin-top: 8px;
  color: #71717a;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}

.cp-stat.accent strong { color: #10b981; }

.cp-marquee {
  overflow: hidden;
  white-space: nowrap;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
  background: #0c0c0c;
  padding: 14px 0;
  color: #71717a;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  letter-spacing: 0.22em;
}

.cp-marquee-inner {
  display: inline-block;
  animation: cpMarquee 24s linear infinite;
}

.cp-marquee-inner span {
  color: #10b981;
  margin: 0 18px;
}

@keyframes cpMarquee {
  to { transform: translateX(-50%); }
}

.cp-section-head {
  display: flex;
  align-items: baseline;
  gap: 16px;
  margin: 34px 0 18px;
  padding-bottom: 14px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}

.cp-section-head span {
  color: #10b981;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
}

.cp-section-head h2 {
  margin: 0;
  color: #f4f4f5;
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.01em;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid rgba(255, 255, 255, 0.09) !important;
  border-radius: 0 !important;
  background: #101010 !important;
}

.cp-card-title {
  margin-bottom: 12px;
  padding-bottom: 9px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
  color: #f4f4f5;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}

.cp-card-title::before {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  margin-right: 9px;
  background: #10b981;
  vertical-align: 1px;
}

.cp-placeholder {
  height: 318px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 20px;
  border: 1px dashed rgba(255, 255, 255, 0.14);
  background: #080808;
  color: #71717a;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
}

.cp-placeholder strong {
  color: #e4e4e7;
  margin-bottom: 6px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.cp-audit {
  margin-top: 10px;
  padding: 12px 13px;
  border: 1px solid rgba(255, 255, 255, 0.09);
  background: #0c0c0c;
  color: #d4d4d8;
  font-size: 0.82rem;
  line-height: 1.52;
}

.cp-good { color: #34d399; font-weight: 800; }
.cp-bad { color: #fb7185; font-weight: 800; }
.cp-warn { color: #fcd34d; font-weight: 800; }

.cp-badge {
  display: inline-block;
  margin-left: 8px;
  padding: 2px 7px;
  border: 1px solid rgba(16, 185, 129, 0.45);
  background: rgba(16, 185, 129, 0.12);
  color: #6ee7b7;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px;
}

.cp-bar-row { margin: 8px 0; }
.cp-bar-label {
  display: flex;
  justify-content: space-between;
  font-size: 11.5px;
  margin-bottom: 4px;
  color: #a1a1aa;
}
.cp-bar-track {
  height: 7px;
  background: #18181b;
  border: 1px solid rgba(255, 255, 255, 0.08);
  overflow: hidden;
}
.cp-bar-fill { height: 100%; }
.cp-bar-fill.red { background: #ef4444; }
.cp-bar-fill.green { background: #10b981; }

.cp-scraper-panel {
  margin-top: 18px;
  padding: 16px 18px;
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-top: 2px solid #10b981;
  background: #101010;
}

.cp-scraper-title {
  color: #10b981;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  font-weight: 800;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 12px;
}

.cp-scraper-card {
  padding: 12px 14px;
  border: 1px solid rgba(255, 255, 255, 0.09);
  background: #0c0c0c;
  min-height: 74px;
}

.cp-scraper-label {
  color: #71717a;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.cp-scraper-val {
  margin-top: 5px;
  color: #f4f4f5;
  font-size: 1rem;
  font-weight: 800;
}

.cp-stress-banner {
  margin-top: 12px;
  padding: 9px 13px;
  border: 1px solid rgba(16, 185, 129, 0.35);
  background: rgba(16, 185, 129, 0.08);
  color: #6ee7b7;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  font-weight: 700;
}

.cp-stress-banner.review {
  border-color: rgba(251, 191, 36, 0.45);
  background: rgba(251, 191, 36, 0.08);
  color: #fcd34d;
}

.cp-disclaimer {
  margin-top: 24px;
  padding-top: 14px;
  border-top: 1px solid rgba(255, 255, 255, 0.09);
  text-align: center;
  color: #71717a;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
}

div.stButton > button,
div[data-testid="stDownloadButton"] > button {
  width: 100%;
  border-radius: 0 !important;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
  font-size: 12px !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
}

div.stButton > button[kind="primary"] {
  background: #10b981 !important;
  color: #03170e !important;
  border: 1px solid #10b981 !important;
  font-weight: 800 !important;
  padding: 0.65rem 1rem !important;
}

div.stButton > button[kind="primary"]:hover {
  background: #34d399 !important;
  border-color: #34d399 !important;
  color: #03170e !important;
}

div.stButton > button:not([kind="primary"]),
div[data-testid="stDownloadButton"] > button {
  background: #0c0c0c !important;
  color: #e4e4e7 !important;
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
}

div.stButton > button:not([kind="primary"]):hover,
div[data-testid="stDownloadButton"] > button:hover {
  border-color: #10b981 !important;
  color: #6ee7b7 !important;
}

@media (max-width: 900px) {
  .cp-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .cp-stat { border-bottom: 1px solid rgba(255, 255, 255, 0.09); }
  .cp-nav { display: none; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_MAP = {
    "Sample 1 (Portrait)": "portrait",
    "Sample 2 (Profile)": "profile",
    "Sample 3 (Studio)": "studio",
}


def decode_sample(sample_key: str) -> bytes:
    data_url = generate_sample_portrait(SAMPLE_MAP[sample_key])
    _, _, encoded = data_url.partition(",")
    return base64.b64decode(encoded)


def rgb_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def build_heatmap(
    orig_rgb: np.ndarray,
    cloaked_rgb: np.ndarray,
    landmarks: list[tuple[int, int]],
) -> np.ndarray:
    """Exact 20x amplified cyan noise map with crosshair reticles from app.py."""
    diff = np.abs(cloaked_rgb.astype(np.float32) - orig_rgb.astype(np.float32))
    gray_amp = cv2.cvtColor(
        np.clip(diff * 20.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
    )
    heatmap = np.zeros_like(orig_rgb)
    heatmap[:, :, 0] = (gray_amp * 0.1).astype(np.uint8)
    heatmap[:, :, 1] = gray_amp
    heatmap[:, :, 2] = gray_amp
    for lx, ly in landmarks:
        cv2.circle(heatmap, (lx, ly), 4, (255, 255, 255), -1)
        cv2.circle(heatmap, (lx, ly), 9, (56, 189, 248), 1)
        cv2.circle(heatmap, (lx, ly), 12, (56, 189, 248), 1)
        cv2.line(heatmap, (lx - 15, ly), (lx - 7, ly), (56, 189, 248), 1)
        cv2.line(heatmap, (lx + 7, ly), (lx + 15, ly), (56, 189, 248), 1)
        cv2.line(heatmap, (lx, ly - 15), (lx, ly - 7), (56, 189, 248), 1)
        cv2.line(heatmap, (lx, ly + 7), (lx, ly + 15), (56, 189, 248), 1)
    return heatmap


def load_validated_image(image_bytes: bytes) -> tuple[Image.Image, str, dict]:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large. Maximum upload size is 24 MB.")
    raw_img = Image.open(io.BytesIO(image_bytes))
    width, height = raw_img.size
    if width < 64 or height < 64:
        raise ValueError("Image must be at least 64 x 64 pixels.")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions exceed the 25-megapixel limit.")
    raw_img.load()

    exif_status = inspect_exif(raw_img)
    exif_diff = get_exif_diff(raw_img)
    rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")

    # Cap resolution for CPU memory & latency on free cloud hosting
    if max(rgb_img.size) > 640:
        rgb_img.thumbnail((640, 640), Image.Resampling.LANCZOS)

    return rgb_img, exif_status, exif_diff


def render_split_compare(orig_url: str, cloak_url: str) -> None:
    split_html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #080808; font-family: ui-monospace, monospace; }
.wrap {
  position: relative;
  width: 100%;
  height: 318px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  overflow: hidden;
  background: #080808;
  --split: 50%;
}
.wrap img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  user-select: none;
  pointer-events: none;
}
.after { clip-path: inset(0 calc(100% - var(--split)) 0 0); }
.divider {
  position: absolute;
  top: 0;
  bottom: 0;
  left: var(--split);
  width: 2px;
  background: #10b981;
  box-shadow: 0 0 12px rgba(16, 185, 129, 0.85);
  pointer-events: none;
  z-index: 4;
}
.tag {
  position: absolute;
  top: 10px;
  z-index: 5;
  padding: 4px 9px;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.1em;
  pointer-events: none;
}
.tag.left { left: 10px; background: #10b981; color: #03170e; }
.tag.right { right: 10px; background: rgba(12, 12, 12, 0.88); color: #f4f4f5; border: 1px solid rgba(255,255,255,0.18); }
.slider {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  appearance: none;
  -webkit-appearance: none;
  background: transparent;
  cursor: ew-resize;
  z-index: 6;
}
.slider::-webkit-slider-runnable-track { height: 100%; background: transparent; }
.slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 20px;
  height: 44px;
  border: 1px solid #10b981;
  background: rgba(12, 12, 12, 0.92);
}
.slider::-moz-range-track { height: 100%; background: transparent; border: 0; }
.slider::-moz-range-thumb {
  width: 20px;
  height: 44px;
  border-radius: 0;
  border: 1px solid #10b981;
  background: rgba(12, 12, 12, 0.92);
}
</style>
</head>
<body>
<div class="wrap" id="box">
  <img src="__ORIG__" alt="Original">
  <img class="after" src="__CLOAK__" alt="Cloaked">
  <span class="tag left">CLOAKED</span>
  <span class="tag right">ORIGINAL</span>
  <div class="divider"></div>
  <input class="slider" id="rng" type="range" min="0" max="100" value="50" aria-label="Compare original and cloaked image">
</div>
<script>
const box = document.getElementById("box");
const rng = document.getElementById("rng");
rng.addEventListener("input", () => {
  box.style.setProperty("--split", rng.value + "%");
});
</script>
</body>
</html>"""
    split_html = split_html.replace("__ORIG__", orig_url).replace("__CLOAK__", cloak_url)
    components.html(split_html, height=322, scrolling=False)


def build_evidence_report(res: dict) -> bytes:
    report = {
        "application": "CloakPixel AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "privacy_score": res["privacy_score"],
        "metrics": {
            "original_cosine_similarity": res["orig_cos"],
            "cloaked_cosine_similarity": res["cloaked_cos"],
            "original_match_percent": res["orig_match"],
            "cloaked_match_percent": res["cloak_match"],
            "ssim": f"{res['ssim']:.4f}",
            "psnr_db": f"{res['psnr']:.2f}",
            "inference_ms": res["elapsed_ms"],
            "detected_landmarks": res["landmarks_count"],
            "pgd_steps": res["steps"],
        },
        "detector": {
            "original_faces": res["orig_faces"],
            "cloaked_faces": res["cloaked_faces"],
            "original": res["orig_haar_url"],
            "cloaked": res["cloaked_haar_url"],
        },
        "exif": res["exif_diff"],
        "disclaimer": (
            "Hosted CPU demonstration for privacy research. Similarity uses a local ResNet18 "
            "feature model and does not guarantee resistance to unknown recognition systems."
        ),
    }
    return json.dumps(report, indent=2).encode("utf-8")


# ---------------------------------------------------------
# HEADER, HERO, STATS & MARQUEE
# ---------------------------------------------------------
res = st.session_state.get("cloak_result")
stress = st.session_state.get("stress_result")

st.markdown(
    """
<div class="cp-topbar">
  <div class="cp-brand"><span class="cp-diamond"></span>CLOAKPIXEL AI</div>
  <div class="cp-nav">
    <span>01 OVERVIEW</span>
    <span>02 CLOAKER</span>
    <span>03 EOT-PGD</span>
    <span>04 CLOUD CPU</span>
    <span class="cp-nav-cta">CLOAK PHOTO →</span>
  </div>
</div>
<div class="cp-hero">
  <div class="cp-eyebrow">01 / 04 — BIOMETRIC ADVERSARIAL DEFENSE</div>
  <h1 class="cp-hero-title">CloakPixel AI v2.0</h1>
  <p class="cp-hero-sub">
    Apply face-region EOT-PGD perturbations and strip metadata-sensitive EXIF tags before sharing portraits online.
    Hosted demo runs in memory on a remote CPU server (not offline) — use a sample or only your own consenting photo.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

if res is None:
    stat_time, stat_ssim, stat_psnr, stat_cos, stat_cos_label = (
        "--",
        "--",
        "--",
        "--",
        "COSINE MATCH (RUN TO MEASURE)",
    )
else:
    stat_time = f"{res['elapsed_ms'] / 1000:.1f}s" if res["elapsed_ms"] >= 1000 else f"{res['elapsed_ms']}ms"
    stat_ssim = f"{res['ssim']:.4f}"
    stat_psnr = f"{res['psnr']:.2f} dB"
    stat_cos = f"{res['cloaked_cos']:.3f}"
    stat_cos_label = f"COSINE MATCH (FROM {res['orig_cos']:.3f})"

st.markdown(
    f"""
<div class="cp-stats">
  <div class="cp-stat"><strong>{stat_time}</strong><span>LIVE INFERENCE</span></div>
  <div class="cp-stat"><strong>{stat_ssim}</strong><span>SSIM VISUAL FIDELITY</span></div>
  <div class="cp-stat"><strong>{stat_psnr}</strong><span>PSNR SIGNAL QUALITY</span></div>
  <div class="cp-stat accent"><strong>{stat_cos}</strong><span>{stat_cos_label}</span></div>
</div>
<div class="cp-marquee">
  <div class="cp-marquee-inner">
    CLOAKPIXEL V2.0 <span>*</span> PYTORCH KEYPOINTRCNN <span>*</span> EOT-PGD PERTURBATION <span>*</span> HOSTED CPU DEMO <span>*</span> ZERO-TRACE EXIF STRIPPING <span>*</span>
    CLOAKPIXEL V2.0 <span>*</span> PYTORCH KEYPOINTRCNN <span>*</span> EOT-PGD PERTURBATION <span>*</span> HOSTED CPU DEMO <span>*</span> ZERO-TRACE EXIF STRIPPING <span>*</span>
  </div>
</div>
<div class="cp-section-head"><span>01</span><h2>Portrait Cloaking Engine</h2></div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 3-CARD WORKSPACE
# ---------------------------------------------------------
col1, col2, col3 = st.columns([0.92, 1.08, 0.92], gap="medium")

with col1:
    with st.container(border=True):
        st.markdown('<div class="cp-card-title">1. Upload Portrait Photo</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Image source",
            ["Sample", "Upload", "Webcam"],
            horizontal=True,
            label_visibility="collapsed",
        )

        image_bytes = None
        image_label = None

        if mode == "Sample":
            sample_choice = st.selectbox("Built-in sample", list(SAMPLE_MAP.keys()))
            image_bytes = decode_sample(sample_choice)
            image_label = sample_choice
        elif mode == "Upload":
            uploaded = st.file_uploader("Upload portrait", type=["png", "jpg", "jpeg", "webp"])
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                image_label = uploaded.name
        else:
            captured = st.camera_input("Capture portrait")
            if captured is not None:
                image_bytes = captured.getvalue()
                image_label = "Webcam Capture"

        if image_bytes is not None:
            try:
                preview_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
                st.image(preview_img, caption=image_label)
            except Exception as exc:
                st.error(f"Could not read image: {exc}")
                image_bytes = None
        else:
            st.markdown(
                '<div class="cp-placeholder" style="height:180px;"><strong>No Photo Selected</strong>Upload a portrait or select a sample.</div>',
                unsafe_allow_html=True,
            )

        epsilon = st.slider(
            "Perturbation Budget (Epsilon)",
            min_value=0.010,
            max_value=0.060,
            value=0.025,
            step=0.005,
            format="%.3f",
        )
        simulate_jpeg = st.checkbox("Simulate Social Media JPEG-75 Compression", value=True)
        if SUPPORTS_STEPS:
            fast_mode = st.checkbox("Fast Demo Mode (6 EOT-PGD steps)", value=True)
            pgd_steps = 6 if fast_mode else 12
        else:
            pgd_steps = 12

        run_btn = st.button("Protect Your Portrait Now", type="primary", key="protect_btn")

if run_btn:
    if image_bytes is None:
        st.warning("Upload a portrait photo, capture a webcam frame, or select a sample first.")
    else:
        try:
            orig_pil, exif_status, exif_diff = load_validated_image(image_bytes)
            orig_rgb = np.array(orig_pil)

            with st.spinner(f"Detecting landmarks and running {pgd_steps}-step EOT-PGD on CPU..."):
                t0 = time.perf_counter()
                detection = detect_facial_landmarks(orig_rgb)
                box, landmarks = detection
                ref_emb = extract_embedding(orig_rgb, box)

                cloak_kwargs = {"epsilon": epsilon, "detection": detection}
                if SUPPORTS_STEPS:
                    cloak_kwargs["steps"] = pgd_steps

                cloaked_rgb, _, _ = apply_cloak(orig_rgb, **cloak_kwargs)
                audited_rgb = jpeg_roundtrip(cloaked_rgb, 75) if simulate_jpeg else cloaked_rgb

                ssim_val = compute_ssim(orig_rgb, cloaked_rgb)
                psnr_val = compute_psnr(orig_rgb, cloaked_rgb)
                heatmap = build_heatmap(orig_rgb, cloaked_rgb, landmarks)

                # Exact baseline comparison from app.py do_POST (orig JPEG-85 vs audited cloaked)
                jpeg_embedding = extract_embedding(jpeg_roundtrip(orig_rgb, 85), box)
                cloaked_embedding = extract_embedding(audited_rgb, box)
                orig_cos = float(np.clip(np.dot(ref_emb, jpeg_embedding), -1.0, 1.0))
                cloaked_cos = float(np.clip(np.dot(ref_emb, cloaked_embedding), -1.0, 1.0))

                orig_match = round(max(0.0, min(100.0, orig_cos * 100.0)), 1)
                cloak_match = round(max(0.0, min(100.0, cloaked_cos * 100.0)), 1)

                privacy_score = compute_privacy_score(
                    original_cosine=orig_cos,
                    cloaked_cosine=cloaked_cos,
                    ssim=ssim_val,
                    exif_count_removed=exif_diff["metadata_count_removed"],
                    jpeg_stress_match=cloak_match,
                )

                orig_haar, orig_faces = run_haar_verification(orig_rgb, box)
                cloaked_haar, cloaked_faces = run_haar_verification(cloaked_rgb, box)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

            st.session_state["cloak_result"] = {
                "label": image_label,
                "orig_rgb": orig_rgb,
                "cloaked_rgb": cloaked_rgb,
                "box": box,
                "ref_emb": ref_emb,
                "heatmap": heatmap,
                "png_bytes": rgb_to_png_bytes(cloaked_rgb),
                "orig_url": to_data_url(orig_rgb),
                "cloak_url": to_data_url(cloaked_rgb),
                "elapsed_ms": elapsed_ms,
                "ssim": ssim_val,
                "psnr": psnr_val,
                "orig_cos": orig_cos,
                "cloaked_cos": cloaked_cos,
                "orig_match": orig_match,
                "cloak_match": cloak_match,
                "test_mode": "JPEG-75" if simulate_jpeg else "Direct PNG",
                "landmarks_count": len(landmarks),
                "steps": pgd_steps,
                "epsilon": epsilon,
                "exif_status": exif_status,
                "exif_diff": exif_diff,
                "privacy_score": privacy_score,
                "status": "SHIELD ACTIVE - SCRAPER DEFEATED" if cloaked_cos < 0.30 else "INCREASE EPSILON",
                "orig_haar": orig_haar,
                "cloaked_haar": cloaked_haar,
                "orig_haar_url": to_data_url(orig_haar),
                "cloaked_haar_url": to_data_url(cloaked_haar),
                "orig_faces": orig_faces,
                "cloaked_faces": cloaked_faces,
            }
            st.session_state.pop("stress_result", None)
            st.rerun()
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

with col2:
    with st.container(border=True):
        st.markdown('<div class="cp-card-title">2. Cloaked Image (Before / After)</div>', unsafe_allow_html=True)
        if res is None:
            st.markdown(
                """
<div class="cp-placeholder">
  <strong>Awaiting Shield Activation</strong>
  Upload a portrait and click Protect Your Portrait Now to run biometric attacker verification.
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            render_split_compare(res["orig_url"], res["cloak_url"])

            status_cls = "cp-good" if res["cloaked_cos"] < 0.30 else "cp-warn"
            bar_cls = "green" if res["cloaked_cos"] < 0.30 else "red"
            drop_label = (
                f"{max(0.0, (1.0 - res['cloak_match'] / res['orig_match']) * 100.0):.0f}% Lower Match"
                if res["orig_match"] > 0
                else "Baseline 0%"
            )
            elapsed_str = f"{res['elapsed_ms'] / 1000:.1f}s" if res["elapsed_ms"] >= 1000 else f"{res['elapsed_ms']} ms"
            safe_exif = html.escape(str(res["exif_status"]))
            safe_status = html.escape(res["status"])

            st.markdown(
                f"""
<div class="cp-audit">
  <strong>Defense Status:</strong> <span class="{status_cls}">{safe_status}</span><br>
  <strong>Privacy Score:</strong> <strong>{res['privacy_score']['total']} / 100 ({res['privacy_score']['grade']})</strong><br>
  <strong>Landmarks Locked:</strong> {res['landmarks_count']} keypoints · <strong>Steps:</strong> {res['steps']} · <strong>ε:</strong> {res['epsilon']:.3f}<br>
  <strong>Local cosine similarity:</strong> <code>{res['orig_cos']:.3f}</code> → <span class="cp-good">{res['cloaked_cos']:.3f}</span>
  <span class="cp-badge">{drop_label}</span>
  <div class="cp-bar-row">
    <div class="cp-bar-label"><span>Original image (JPEG-85 baseline)</span><strong class="cp-bad">{res['orig_match']:.1f}%</strong></div>
    <div class="cp-bar-track"><div class="cp-bar-fill red" style="width:{min(100.0, res['orig_match']):.1f}%;"></div></div>
  </div>
  <div class="cp-bar-row">
    <div class="cp-bar-label"><span>Cloaked image ({html.escape(res['test_mode'])})</span><strong class="{status_cls}">{res['cloak_match']:.1f}%</strong></div>
    <div class="cp-bar-track"><div class="cp-bar-fill {bar_cls}" style="width:{min(100.0, res['cloak_match']):.1f}%;"></div></div>
  </div>
  <strong>SSIM:</strong> {res['ssim']:.4f} · <strong>EXIF:</strong> {safe_exif} · <strong>Time:</strong> {elapsed_str}<br>
  <span style="color:#71717a;font-size:11px;">Local ResNet18 proxy metric — not a guarantee against external commercial face-recognition systems.</span>
</div>
""",
                unsafe_allow_html=True,
            )

            dl1, dl2 = st.columns(2, gap="small")
            with dl1:
                st.download_button(
                    "Download PNG",
                    data=res["png_bytes"],
                    file_name="cloaked_protected.png",
                    mime="image/png",
                )
            with dl2:
                st.download_button(
                    "Export Evidence",
                    data=build_evidence_report(res),
                    file_name="cloakpixel-evidence-report.json",
                    mime="application/json",
                )

with col3:
    with st.container(border=True):
        st.markdown('<div class="cp-card-title">3. 20x Amplified Biometric Noise Map</div>', unsafe_allow_html=True)
        if res is None:
            st.markdown(
                """
<div class="cp-placeholder">
  <strong>Adversarial Mask Preview</strong>
  Cyan shield locks onto detected facial landmarks while wiping hidden EXIF tags.
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.image(res["heatmap"], caption="20x amplified noise + landmark crosshairs")

        st.markdown(
            """
<div class="cp-audit">
  <strong style="color:#10b981;">How You Can Verify:</strong><br>
  • <strong>Left vs. Middle:</strong> Visually untouched (<code>SSIM &gt; 0.97</code>).<br>
  • <strong>Right Panel:</strong> Cyan crosshairs lock onto detected facial landmarks (eyes, nose, ears) while wiping hidden EXIF GPS tags.
</div>
""",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# LIVE AI SCRAPER & STRESS TEST BAR
# ---------------------------------------------------------
st.markdown(
    '<div class="cp-scraper-panel"><div class="cp-scraper-title">Live AI Scraper &amp; Deepfake Test</div></div>',
    unsafe_allow_html=True,
)
sc1, sc2, sc3 = st.columns([1, 1.15, 0.9], gap="small")

with sc1:
    orig_html = (
        "-- Identity Match"
        if res is None
        else f'<span class="cp-bad">{res["orig_match"]:.1f}% Identity Match</span> — Vulnerable'
    )
    st.markdown(
        f'<div class="cp-scraper-card"><div class="cp-scraper-label">Original Image vs. Reference</div><div class="cp-scraper-val">{orig_html}</div></div>',
        unsafe_allow_html=True,
    )

with sc2:
    if stress is not None:
        s_cls = "cp-good" if stress["still_protected"] else "cp-warn"
        cloak_html = f'<span class="{s_cls}">{stress["stress_match"]:.1f}% Identity Match</span> — After JPEG-75 (90%)'
    elif res is not None:
        c_cls = "cp-good" if res["cloaked_cos"] < 0.30 else "cp-warn"
        cloak_html = f'<span class="{c_cls}">{res["cloak_match"]:.1f}% Identity Match</span> — {html.escape(res["status"])}'
    else:
        cloak_html = "-- Identity Match"
    st.markdown(
        f'<div class="cp-scraper-card"><div class="cp-scraper-label">Cloaked / Compressed vs. Reference</div><div class="cp-scraper-val">{cloak_html}</div></div>',
        unsafe_allow_html=True,
    )

with sc3:
    st.write("")
    stress_btn = st.button("↻ Compress & Re-Test (JPEG-75)", key="stress_btn", disabled=(res is None))

if stress_btn and res is not None:
    try:
        with st.spinner("Resizing to 90%, compressing at JPEG-75, and re-testing..."):
            ch, cw = res["cloaked_rgb"].shape[:2]
            sw, sh = max(1, round(cw * 0.9)), max(1, round(ch * 0.9))
            resized = np.array(
                Image.fromarray(res["cloaked_rgb"]).resize((sw, sh), Image.Resampling.BILINEAR)
            )
            stress_rgb = jpeg_roundtrip(resized, 75)
            stress_cos, stress_match = measure_compressed_match(
                res["orig_rgb"],
                stress_rgb,
                res["box"],
                original_embedding=res["ref_emb"],
            )
            still_protected = stress_match < 30.0
            st.session_state["stress_result"] = {
                "stress_cos": stress_cos,
                "stress_match": stress_match,
                "still_protected": still_protected,
            }
            st.rerun()
    except Exception as exc:
        st.error(f"Compression stress test failed: {exc}")

if stress is not None:
    banner_cls = "cp-stress-banner" if stress["still_protected"] else "cp-stress-banner review"
    banner_txt = "Still Protected" if stress["still_protected"] else "Protection Needs Review"
    st.markdown(
        f'<div class="{banner_cls}">Post-Compression (90% scale, JPEG-75) Match: {stress["stress_match"]:.1f}% (cosine {stress["stress_cos"]:.3f}) — {banner_txt}</div>',
        unsafe_allow_html=True,
    )

if res is not None:
    with st.expander("Live Verification (Haar Face Detector)"):
        v1, v2 = st.columns(2)
        v1.image(res["orig_haar"], caption=f"Original ({res['orig_faces']} face(s))")
        v2.image(res["cloaked_haar"], caption=f"Cloaked ({res['cloaked_faces']} face(s))")

    with st.expander("View Stripped EXIF Tags & Privacy Score Breakdown"):
        st.json({"exif": res["exif_diff"], "privacy_score": res["privacy_score"]})

st.markdown(
    '<div class="cp-disclaimer">CLOAKPIXEL AI V2.0 · Hosted CPU demo processes images in memory on a remote server. Run locally via VS Code for offline inference.</div>',
    unsafe_allow_html=True,
)
