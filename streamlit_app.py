import base64
import io
import time

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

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
)

st.set_page_config(
    page_title="CloakPixel AI — Adversarial Privacy Shield",
    layout="wide",
)

st.title("CloakPixel AI")
st.caption(
    "Biometric adversarial defense using PyTorch KeypointRCNN + 12-step EOT-PGD. "
    "Hosted demo notice: images uploaded here are processed in memory on a remote server "
    "(not saved to disk, not offline). Use a sample or only your own consenting photo."
)

SAMPLE_MAP = {
    "Sample 1 (Portrait)": "portrait",
    "Sample 2 (Profile)": "profile",
    "Sample 3 (Studio)": "studio",
}


def decode_sample(sample_key: str) -> bytes:
    data_url = generate_sample_portrait(SAMPLE_MAP[sample_key])
    _, _, encoded = data_url.partition(",")
    return base64.b64decode(encoded)


def build_noise_map(
    orig_rgb: np.ndarray,
    cloaked_rgb: np.ndarray,
    landmarks: list[tuple[int, int]],
) -> Image.Image:
    diff = np.abs(cloaked_rgb.astype(np.float32) - orig_rgb.astype(np.float32))
    amp = np.clip(diff.mean(axis=2) * 20.0, 0, 255).astype(np.uint8)
    noise_rgb = np.zeros_like(cloaked_rgb)
    noise_rgb[:, :, 1] = amp
    noise_rgb[:, :, 2] = (amp * 0.85).astype(np.uint8)

    noise_pil = Image.fromarray(noise_rgb)
    if landmarks:
        draw = ImageDraw.Draw(noise_pil)
        radius = max(4, min(noise_pil.size) // 60)
        for lx, ly in landmarks:
            draw.ellipse(
                (lx - radius, ly - radius, lx + radius, ly + radius),
                outline=(220, 255, 255),
                width=2,
            )
    return noise_pil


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

    # Cap large uploads to reduce RAM and CPU time on free cloud containers
    if max(rgb_img.size) > 1024:
        rgb_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    return rgb_img, exif_status, exif_diff


left_col, right_col = st.columns([1, 2])

with left_col:
    st.subheader("1. Choose Portrait Photo")
    mode = st.radio(
        "Image source",
        ["Try a Sample", "Upload Photo", "Live Webcam"],
        horizontal=True,
    )

    image_bytes = None
    image_label = None

    if mode == "Try a Sample":
        sample_choice = st.selectbox("Built-in sample", list(SAMPLE_MAP.keys()))
        image_bytes = decode_sample(sample_choice)
        image_label = sample_choice
    elif mode == "Upload Photo":
        uploaded = st.file_uploader("Upload portrait", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            image_label = uploaded.name
    else:
        captured = st.camera_input("Capture portrait")
        if captured is not None:
            image_bytes = captured.getvalue()
            image_label = "Webcam Capture"

    epsilon = st.slider(
        "Perturbation Budget (Epsilon)",
        min_value=0.01,
        max_value=0.06,
        value=0.025,
        step=0.005,
    )
    simulate_jpeg = st.checkbox("Simulate Social Media JPEG-75 Compression", value=True)
    run_btn = st.button("Protect Your Portrait Now", type="primary")

    if image_bytes is not None:
        try:
            preview_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            st.image(preview_img, caption=f"Selected: {image_label}")
        except Exception as exc:
            st.error(f"Could not read image: {exc}")
            image_bytes = None

if run_btn:
    if image_bytes is None:
        st.warning("Upload a photo, take a webcam snapshot, or select a sample first.")
    else:
        try:
            orig_pil, exif_status, exif_diff = load_validated_image(image_bytes)
            orig_rgb = np.array(orig_pil)

            with st.spinner("Detecting landmarks and running 12-step EOT-PGD on CPU..."):
                t0 = time.perf_counter()
                detection = detect_facial_landmarks(orig_rgb)
                box, landmarks = detection
                orig_emb = extract_embedding(orig_rgb, box)

                # Reuse detection so KeypointRCNN only runs once per image
                cloaked_rgb, box, landmarks = apply_cloak(
                    orig_rgb,
                    epsilon=epsilon,
                    detection=detection,
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

                ssim_score = compute_ssim(orig_rgb, cloaked_rgb)
                psnr_score = compute_psnr(orig_rgb, cloaked_rgb)

                if simulate_jpeg:
                    orig_tested = jpeg_roundtrip(orig_rgb, quality=75)
                    cloaked_tested = jpeg_roundtrip(cloaked_rgb, quality=75)
                    test_label = "JPEG-75"
                else:
                    orig_tested = orig_rgb
                    cloaked_tested = cloaked_rgb
                    test_label = "Direct"

                orig_cos, orig_match = measure_compressed_match(
                    orig_rgb, orig_tested, box, original_embedding=orig_emb
                )
                cloaked_cos, cloaked_match = measure_compressed_match(
                    orig_rgb, cloaked_tested, box, original_embedding=orig_emb
                )

                privacy = compute_privacy_score(
                    original_cosine=orig_cos,
                    cloaked_cosine=cloaked_cos,
                    ssim=ssim_score,
                    exif_count_removed=exif_diff["metadata_count_removed"],
                    jpeg_stress_match=cloaked_match,
                )

                noise_pil = build_noise_map(orig_rgb, cloaked_rgb, landmarks)
                orig_haar, orig_faces = run_haar_verification(orig_rgb, box)
                cloaked_haar, cloaked_faces = run_haar_verification(cloaked_rgb, box)

            png_buf = io.BytesIO()
            Image.fromarray(cloaked_rgb).save(png_buf, format="PNG")

            st.session_state["cloak_result"] = {
                "label": image_label,
                "orig_rgb": orig_rgb,
                "cloaked_rgb": cloaked_rgb,
                "noise_pil": noise_pil,
                "png_bytes": png_buf.getvalue(),
                "elapsed_ms": elapsed_ms,
                "ssim": ssim_score,
                "psnr": psnr_score,
                "orig_cos": orig_cos,
                "orig_match": orig_match,
                "cloaked_cos": cloaked_cos,
                "cloaked_match": cloaked_match,
                "test_label": test_label,
                "landmarks_count": len(landmarks),
                "exif_status": exif_status,
                "exif_diff": exif_diff,
                "privacy": privacy,
                "orig_haar": orig_haar,
                "orig_faces": orig_faces,
                "cloaked_haar": cloaked_haar,
                "cloaked_faces": cloaked_faces,
            }
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

with right_col:
    res = st.session_state.get("cloak_result")
    if res is None:
        st.info("Click **Protect Your Portrait Now** to generate a cloaked image and telemetry.")
    else:
        st.subheader(f"2. Defense Results ({res['label']})")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Processing Time", f"{res['elapsed_ms']} ms")
        m2.metric("Visual Fidelity (SSIM)", f"{res['ssim']:.4f}")
        m3.metric("Signal Quality (PSNR)", f"{res['psnr']:.2f} dB")
        m4.metric(
            "Privacy Score",
            f"{res['privacy']['total']} / 100",
            f"Grade {res['privacy']['grade']}",
        )

        img_col1, img_col2 = st.columns(2)
        img_col1.image(res["cloaked_rgb"], caption="Cloaked Image (Visually Unchanged)")
        img_col2.image(res["noise_pil"], caption="20x Amplified Biometric Noise Map")

        st.markdown(
            f"**Landmarks Locked:** {res['landmarks_count']} keypoints  \n"
            f"**Cosine Similarity ({res['test_label']}):** "
            f"`{res['orig_cos']:.3f}` → `{res['cloaked_cos']:.3f}`  \n"
            f"**EXIF Metadata:** {res['exif_status']}"
        )

        st.write(f"Uncloaked Scraper ({res['test_label']}): **{res['orig_match']}%**")
        st.progress(min(1.0, max(0.0, res["orig_match"] / 100.0)))
        st.write(f"Cloaked Scraper ({res['test_label']}): **{res['cloaked_match']}%**")
        st.progress(min(1.0, max(0.0, res["cloaked_match"] / 100.0)))

        st.download_button(
            "Download Cloaked PNG (EXIF-Free)",
            data=res["png_bytes"],
            file_name="cloaked_portrait.png",
            mime="image/png",
        )

        with st.expander("Live Verification (Haar Face Detector)"):
            v1, v2 = st.columns(2)
            v1.image(res["orig_haar"], caption=f"Original ({res['orig_faces']} face(s))")
            v2.image(res["cloaked_haar"], caption=f"Cloaked ({res['cloaked_faces']} face(s))")

        with st.expander("View Stripped EXIF Tags & Score Breakdown"):
            st.json({"exif": res["exif_diff"], "privacy_score": res["privacy"]})
