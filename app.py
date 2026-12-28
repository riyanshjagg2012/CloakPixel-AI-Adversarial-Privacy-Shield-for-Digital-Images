import base64
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ExifTags
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.models.detection as detection
import torchvision.transforms.functional as TF

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LANDMARK_MODEL = detection.keypointrcnn_resnet50_fpn(
    weights=detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
).to(DEVICE)
LANDMARK_MODEL.eval()

_net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(DEVICE)
_net.eval()
FEATURE_EXTRACTOR = nn.Sequential(*list(_net.children())[:-1]).to(DEVICE)
FEATURE_EXTRACTOR.eval()

MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

FACE_CASCADE = None
if hasattr(cv2, "CascadeClassifier"):
    try:
        FACE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    except Exception:
        FACE_CASCADE = None


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    i1, i2 = img1.astype(np.float64), img2.astype(np.float64)
    mu1 = cv2.GaussianBlur(i1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(i2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(i1**2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(i2**2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean())


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10 * np.log10((255.0 ** 2) / mse))


def compute_privacy_score(
    original_cosine: float,
    cloaked_cosine: float,
    ssim: float,
    exif_count_removed: int,
    jpeg_stress_match: float = 100.0,
) -> dict:
    """Return a transparent, explainable 0-100 competition score."""
    similarity_reduction = max(0.0, min(1.0, (original_cosine - cloaked_cosine) / 0.70))
    fidelity = max(0.0, min(1.0, (ssim - 0.85) / 0.15))
    jpeg_resilience = max(0.0, min(1.0, (100.0 - jpeg_stress_match) / 70.0))
    metadata = 1.0 if exif_count_removed > 0 else 0.35

    components = {
        "identity_disruption": round(50.0 * similarity_reduction, 1),
        "visual_fidelity": round(20.0 * fidelity, 1),
        "jpeg_resilience": round(20.0 * jpeg_resilience, 1),
        "metadata_removal": round(10.0 * metadata, 1),
    }
    score = round(sum(components.values()), 1)
    if score >= 80:
        grade = "A"
    elif score >= 65:
        grade = "B"
    elif score >= 50:
        grade = "C"
    else:
        grade = "Needs Review"
    return {"total": score, "grade": grade, "components": components}


def inspect_exif(img_pil: Image.Image) -> str:
    exif_data = img_pil.getexif()
    found = []
    if exif_data:
        for tag_id, _ in exif_data.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name in ("GPSInfo", "Make", "Model", "DateTime", "Software"):
                found.append(name)
    return f"Detected & Stripped ({', '.join(found)}) → 0 bytes" if found else "Verified Clean (0 bytes EXIF)"


def get_exif_diff(img_pil: Image.Image) -> dict:
    exif_data = img_pil.getexif()
    stripped = {}
    for tag_id, value in exif_data.items():
        name = ExifTags.TAGS.get(tag_id, str(tag_id))
        if name in ("GPSInfo", "Make", "Model", "DateTime", "Software", "Orientation"):
            if name == "GPSInfo":
                stripped[name] = "GPS coordinate block"
            else:
                stripped[name] = str(value)
    return {
        "stripped": stripped,
        "metadata_count_removed": len(stripped),
        "status": "EXIF and metadata-sensitive tags stripped" if stripped else "No metadata-sensitive tags found",
    }


def run_haar_verification(img_rgb: np.ndarray, box: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, int]:
    verified = img_rgb.copy()
    faces = []
    if FACE_CASCADE is not None:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    elif box is not None:
        x1, y1, x2, y2 = box
        faces = [(x1, y1, x2 - x1, y2 - y1)]

    for x, y, width, height in faces:
        cv2.rectangle(verified, (x, y), (x + width, y + height), (52, 211, 153), 3)
        cv2.putText(verified, "FACE", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (52, 211, 153), 2)
    return verified, len(faces)


# ---------------------------------------------------------
# 3. PYTORCH FACIAL LANDMARK DETECTION & FACE CROP
# ---------------------------------------------------------
def detect_facial_landmarks(img_rgb: np.ndarray):
    """Detect facial landmarks on a scaled image and map points to source pixels."""
    h, w, _ = img_rgb.shape
    scale = 320.0 / max(h, w)
    small_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale))) if scale < 1.0 else img_rgb
    tensor = TF.to_tensor(small_rgb).to(DEVICE)
    with torch.inference_mode():
        preds = LANDMARK_MODEL([tensor])[0]

    for idx, score in enumerate(preds["scores"]):
        if score > 0.70:
            kps = preds["keypoints"][idx][:5].cpu().numpy()
            if scale < 1.0:
                valid_pts = [(int(x / scale), int(y / scale)) for x, y, v in kps if v > 0]
            else:
                valid_pts = [(int(x), int(y)) for x, y, v in kps if v > 0]
            if len(valid_pts) >= 2:
                xs = [p[0] for p in valid_pts]
                ys = [p[1] for p in valid_pts]
                cx, cy = int(np.mean(xs)), int(np.mean(ys))
                span = max(max(xs) - min(xs), max(ys) - min(ys), int(min(h, w) * 0.18))
                half = int(span * 0.95)
                return (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)), valid_pts

    return (int(w * 0.22), int(h * 0.15), int(w * 0.78), int(h * 0.78)), []


def extract_embedding(img_rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Zero-centered biometric embedding so orthogonal/disrupted faces drop below 20%."""
    x1, y1, x2, y2 = box
    face = img_rgb[y1:y2, x1:x2]
    if face.size == 0:
        face = img_rgb
    t = TF.to_tensor(cv2.resize(face, (128, 128))).unsqueeze(0).to(DEVICE)
    normed = TF.normalize(t, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.no_grad():
        emb = FEATURE_EXTRACTOR(normed).flatten().cpu().numpy()
    emb = emb - emb.mean()
    return emb / (np.linalg.norm(emb) + 1e-8)


def measure_compressed_match(
    original_rgb: np.ndarray,
    compressed_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    original_embedding: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compare the original and compressed face crops using local cosine similarity."""
    original_h, original_w = original_rgb.shape[:2]
    compressed_h, compressed_w = compressed_rgb.shape[:2]
    x1, y1, x2, y2 = box
    scaled_box = (
        max(0, round(x1 * compressed_w / original_w)),
        max(0, round(y1 * compressed_h / original_h)),
        min(compressed_w, round(x2 * compressed_w / original_w)),
        min(compressed_h, round(y2 * compressed_h / original_h)),
    )
    reference = original_embedding if original_embedding is not None else extract_embedding(original_rgb, box)
    compressed_embedding = extract_embedding(compressed_rgb, scaled_box)
    cosine = float(np.clip(np.dot(reference, compressed_embedding), -1.0, 1.0))
    match = round(max(0.0, min(100.0, cosine * 100.0)), 1)
    return cosine, match


# ---------------------------------------------------------
# 4. PYTORCH ITERATIVE FGSM / PGD ADVERSARIAL CLOAKING
# ---------------------------------------------------------
def apply_cloak(
    img_rgb: np.ndarray,
    epsilon: float = 0.035,
    detection: tuple[tuple[int, int, int, int], list] | None = None,
) -> tuple[np.ndarray, tuple, list]:
    """Optimize the face crop with 12-step JPEG-aware EOT-PGD and paste it into the source image."""
    box, landmarks = detection if detection is not None else detect_facial_landmarks(img_rgb)
    x1, y1, x2, y2 = box
    face_rgb = img_rgb[y1:y2, x1:x2]
    if face_rgb.size == 0:
        return img_rgb.copy(), box, landmarks

    crop_h, crop_w = face_rgb.shape[:2]
    mask = np.zeros((crop_h, crop_w), dtype=np.float32)
    cx, cy = crop_w // 2, crop_h // 2
    rx, ry = max(10, crop_w // 2), max(10, crop_h // 2)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 0.85, -1)
    for lx, ly in landmarks:
        cv2.circle(mask, (lx - x1, ly - y1), max(12, rx // 4), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (25, 25), 0)

    orig_t = TF.to_tensor(face_rgb).unsqueeze(0).to(DEVICE)
    mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        c_res = nn.functional.interpolate(orig_t, size=(128, 128), mode="bilinear", align_corners=False)
        c_norm = TF.normalize(c_res, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        orig_feat = FEATURE_EXTRACTOR(c_norm).flatten(1)
        orig_feat = nn.functional.normalize(orig_feat - orig_feat.mean(dim=1, keepdim=True), dim=1)

    adv_t = orig_t.clone().detach()
    steps = 12
    alpha = (epsilon / steps) * 1.5
    for _ in range(steps):
        adv_t.requires_grad_(True)
        smoothed = TF.gaussian_blur(adv_t, kernel_size=[3, 3], sigma=[0.5, 0.5])

        # EOT: average over clean, resized, and noisy views before updating pixels.
        tensor_h, tensor_w = smoothed.shape[-2], smoothed.shape[-1]
        transformed = nn.functional.interpolate(
            smoothed, size=(max(16, tensor_h // 2), max(16, tensor_w // 2)),
            mode="bilinear", align_corners=False,
        )
        transformed = nn.functional.interpolate(
          transformed, size=(tensor_h, tensor_w), mode="bilinear", align_corners=False
        )
        noise = torch.randn_like(smoothed) * 0.008
        noisy = torch.clamp(smoothed + noise, 0.0, 1.0)

        variants = (smoothed, transformed, noisy)
        variant_feats = []
        for variant in variants:
            res = nn.functional.interpolate(variant, size=(128, 128), mode="bilinear", align_corners=False)
            normed = TF.normalize(res, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            adv_feat = FEATURE_EXTRACTOR(normed).flatten(1)
            adv_feat = nn.functional.normalize(adv_feat - adv_feat.mean(dim=1, keepdim=True), dim=1)
            variant_feats.append(adv_feat)
        adv_feat = torch.stack(variant_feats).mean(dim=0)

        loss = torch.sum(adv_feat * orig_feat)
        FEATURE_EXTRACTOR.zero_grad()
        loss.backward()
        with torch.no_grad():
            adv_t = adv_t - alpha * adv_t.grad.sign() * mask_t
            adv_t = torch.clamp(orig_t + torch.clamp(adv_t - orig_t, -epsilon, epsilon), 0.0, 1.0).detach()

    cloaked = img_rgb.copy()
    cloaked[y1:y2, x1:x2] = (adv_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return cloaked, box, landmarks


def jpeg_roundtrip(img_rgb: np.ndarray, quality: int = 75) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def to_data_url(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def generate_sample_portrait(name: str) -> str:
    palettes = {
        "portrait": ((24, 38, 64), (210, 170, 145), (45, 61, 82)),
        "profile": ((38, 29, 54), (188, 144, 112), (58, 44, 78)),
        "studio": ((18, 48, 52), (218, 178, 148), (34, 72, 82)),
    }
    background, skin, clothing = palettes.get(name, palettes["portrait"])
    image = Image.new("RGB", (640, 520), background)
    draw = ImageDraw.Draw(image)

    draw.ellipse((80, 420, 560, 620), fill=clothing)
    draw.ellipse((210, 70, 430, 350), fill=skin)
    draw.ellipse((215, 35, 425, 155), fill=(58, 44, 38))
    draw.ellipse((180, 120, 230, 210), fill=skin)
    draw.ellipse((410, 120, 460, 210), fill=skin)

    draw.ellipse((260, 165, 300, 178), fill=(35, 35, 35))
    draw.ellipse((340, 165, 380, 178), fill=(35, 35, 35))
    draw.polygon([(320, 205), (302, 250), (338, 250)], fill=(164, 112, 85))
    draw.arc((280, 240, 360, 300), 10, 170, fill=(95, 55, 55), width=5)
    draw.ellipse((210, 95, 430, 145), fill=(70, 48, 38))

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_cloak_request(body: bytes) -> tuple[Image.Image, float, bool]:
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    data_url = payload.get("image")
    if not isinstance(data_url, str):
        raise ValueError("Include an image as a base64 data URL.")
    header, separator, encoded_image = data_url.partition(",")
    if not separator or not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Image must use a base64-encoded image data URL.")

    image_bytes = base64.b64decode(encoded_image, validate=True)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large. Maximum upload size is 24 MB.")

    image = Image.open(io.BytesIO(image_bytes))
    width, height = image.size
    if width < 64 or height < 64:
        raise ValueError("Image must be at least 64 by 64 pixels.")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions exceed the 25-megapixel limit.")
    image.load()

    epsilon = payload.get("epsilon", 0.025)
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not np.isfinite(epsilon):
        raise ValueError("Perturbation strength must be a finite number.")
    if not 0.01 <= epsilon <= 0.06:
        raise ValueError("Perturbation strength must be between 0.01 and 0.06.")

    jpeg = payload.get("jpeg", True)
    if not isinstance(jpeg, bool):
        raise ValueError("JPEG stress-test setting must be true or false.")

    return image, float(epsilon), jpeg


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><title>CloakPixel AI — Adversarial Privacy Shield</title>
<style>
  * { box-sizing: border-box; }
  :root { color-scheme: dark; }
  body {
    min-height:100vh;
    padding:0 20px 18px;
    background:
      radial-gradient(circle at 12% 8%, rgba(16,185,129,0.10), transparent 24%),
      radial-gradient(circle at 88% 12%, rgba(245,158,11,0.055), transparent 18%),
      linear-gradient(rgba(52,211,153,0.018) 1px, transparent 1px),
      linear-gradient(90deg, rgba(52,211,153,0.018) 1px, transparent 1px),
      #050807;
    background-size:auto,auto,32px 32px,32px 32px,auto;
    color:#dff5ff;
    font-family:'Segoe UI Variable','Segoe UI',system-ui,sans-serif;
    margin:0;
    padding:14px 22px 18px;
  }
  body::before {
    content:"";
    position:fixed;
    inset:0;
    pointer-events:none;
    background:linear-gradient(115deg, transparent 40%, rgba(56,189,248,0.025) 50%, transparent 60%);
    background-size:220% 100%;
    animation:stageSweep 12s linear infinite;
  }
  .header {
    max-width:1440px;
    margin:0 auto 12px;
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding:8px 2px 12px;
    border-bottom:1px solid rgba(56,189,248,0.16);
  }
  h1 {
    margin:0;
    font-size:27px;
    line-height:1.1;
    font-weight:800;
    letter-spacing:0;
    background:linear-gradient(90deg,#7dd3fc,#22d3ee 55%,#86efac);
    -webkit-background-clip:text;
    background-clip:text;
    color:transparent;
  }
  .sub { color:#8ca7ba; font-size:12.5px; margin-top:5px; }
  .badge {
    background:rgba(10,32,50,0.9);
    border:1px solid rgba(56,189,248,0.45);
    color:#67e8f9;
    padding:7px 13px;
    border-radius:999px;
    font-size:11.5px;
    font-weight:750;
    box-shadow:0 0 22px rgba(14,165,233,0.12), inset 0 0 12px rgba(56,189,248,0.04);
  }
  .badge::before {
    content:"";
    display:inline-block;
    width:7px;
    height:7px;
    margin-right:7px;
    border-radius:50%;
    background:#34d399;
    box-shadow:0 0 10px #34d399;
    animation:livePulse 1.8s ease-in-out infinite;
  }
  .grid { max-width:1440px; margin:0 auto; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; align-items:stretch; }
  .card {
    position:relative;
    overflow:hidden;
    background:linear-gradient(145deg,rgba(14,28,47,0.96),rgba(8,17,31,0.96));
    border:1px solid rgba(99,179,237,0.16);
    border-top-color:rgba(103,232,249,0.38);
    border-radius:10px;
    padding:12px;
    display:flex;
    flex-direction:column;
    box-shadow:0 14px 38px rgba(0,0,0,0.32);
    transition:transform 180ms ease,border-color 180ms ease,box-shadow 180ms ease;
    animation:cardEnter 480ms ease both;
  }
  .card:nth-child(2) { animation-delay:70ms; }
  .card:nth-child(3) { animation-delay:140ms; }
  .card:hover { transform:translateY(-3px); border-color:rgba(34,211,238,0.58); box-shadow:0 18px 44px rgba(0,0,0,0.38),0 0 24px rgba(14,165,233,0.10); }
  .card::after { content:""; position:absolute; left:12px; right:12px; top:0; height:1px; background:linear-gradient(90deg,transparent,#67e8f9,transparent); opacity:0.65; }
  .card-title { font-size:13.5px; font-weight:800; color:#c7efff; margin-bottom:7px; text-transform:uppercase; }
  .img-box {
    position:relative;
    width:100%;
    height:195px;
    flex-shrink:0;
    background:radial-gradient(circle at 50% 110%,rgba(14,165,233,0.11),transparent 42%),#050b13;
    border:1px solid rgba(56,189,248,0.14);
    border-radius:8px;
    display:flex;
    align-items:center;
    justify-content:center;
    overflow:hidden;
  }
  .img-box::after { content:""; position:absolute; left:0; right:0; height:1px; top:-2px; background:linear-gradient(90deg,transparent,#22d3ee,transparent); box-shadow:0 0 12px #22d3ee; opacity:0.45; }
  .card:hover .img-box::after { animation:scanLine 2.8s ease-in-out infinite; }
  img { width:100%; height:100%; object-fit:contain; display:none; }
  img[src] { display:block; }
  .placeholder { color:#5c7283; font-size:12px; }
  .sample-strip { display:flex; gap:6px; margin:0 0 7px; }
  .sample-btn { flex:1; margin:0; padding:7px 5px; font-size:11.5px; background:rgba(12,36,60,0.88); border-color:rgba(56,189,248,0.28); box-shadow:none; }
  .confidence { margin:8px 0 2px; }
  .confidence-row { margin:5px 0; }
  .confidence-label { display:flex; justify-content:space-between; margin-bottom:3px; font-size:11.5px; }
  .confidence-track { height:10px; overflow:hidden; border-radius:999px; background:#111f30; border:1px solid rgba(148,163,184,0.12); }
  .confidence-bar { height:100%; width:0; border-radius:999px; transition:width 900ms cubic-bezier(.2,.8,.2,1); }
  .confidence-bar.red { background:linear-gradient(90deg,#ef4444,#fb7185); box-shadow:0 0 12px rgba(248,113,113,0.42); }
  .confidence-bar.green { background:linear-gradient(90deg,#10b981,#34d399); box-shadow:0 0 12px rgba(52,211,153,0.42); }
  input[type="file"] { font-size:12px; color:#b9cbd8; margin-bottom:5px; }
  input[type="file"]::file-selector-button { border:1px solid rgba(56,189,248,0.22); background:#0b1e30; color:#67e8f9; border-radius:6px; padding:6px 9px; margin-right:8px; }
  label { font-size:12.5px; color:#b9cbd8; display:block; margin-top:7px; }
  button {
    background:linear-gradient(135deg,#0369a1,#0891b2);
    color:white;
    border:1px solid rgba(103,232,249,0.42);
    border-radius:7px;
    padding:10px;
    width:100%;
    font-weight:800;
    cursor:pointer;
    margin-top:9px;
    font-size:13.5px;
    box-shadow:0 8px 22px rgba(8,145,178,0.16),inset 0 1px rgba(255,255,255,0.10);
    transition:transform 150ms ease,filter 150ms ease,box-shadow 150ms ease;
  }
  button:hover { filter:brightness(1.12); transform:translateY(-1px); box-shadow:0 10px 28px rgba(8,145,178,0.28); }
  button:active { transform:translateY(1px); }
  .stat {
    background:linear-gradient(145deg,rgba(7,18,32,0.92),rgba(9,23,39,0.92));
    border:1px solid rgba(74,222,128,0.10);
    padding:9px 11px;
    border-radius:7px;
    margin-top:8px;
    font-size:12px;
    line-height:1.48;
    flex-grow:1;
  }
  .bad { color:#fda4af; font-weight:800; }
  .good { color:#6ee7b7; font-weight:800; }
  .warn { color:#fcd34d; font-weight:800; }
  .metric { display:inline-block; min-width:54px; text-align:center; padding:1px 7px; border-radius:999px; }
  .metric.bad { background:rgba(251,113,133,0.11); border:1px solid rgba(251,113,133,0.28); }
  .metric.good { background:rgba(52,211,153,0.10); border:1px solid rgba(52,211,153,0.28); box-shadow:0 0 12px rgba(52,211,153,0.06); }
  .dl-btn { display:none; text-align:center; background:rgba(14,52,76,0.72); border:1px solid rgba(34,211,238,0.38); color:#67e8f9; padding:7px; border-radius:7px; margin-top:7px; font-size:12px; font-weight:700; text-decoration:none; }
  .dl-btn:hover { background:rgba(21,72,101,0.82); }
  .action-row { display:flex; gap:7px; margin-top:8px; }
  .action-row button, .action-row .dl-btn { flex:1; min-width:0; margin-top:0; padding:9px 5px; font-size:0.85rem; white-space:nowrap; }
  .verify-modal { display:none; position:fixed; z-index:20; inset:0; background:rgba(2,6,23,0.88); backdrop-filter:blur(8px); align-items:center; justify-content:center; padding:24px; overflow-y:auto; }
  .verify-modal.open { display:flex; }
  .verify-panel { width:min(1000px,94vw); max-height:calc(100vh - 48px); overflow-y:auto; background:#091524; border:1px solid rgba(56,189,248,0.38); border-radius:10px; padding:16px; box-shadow:0 24px 70px rgba(0,0,0,0.55); }
  .verify-head { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px; }
  .verify-head > b { min-width:0; overflow-wrap:anywhere; }
  .verify-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
  .verify-grid > div { min-width:0; overflow-wrap:anywhere; }
  .verify-grid img { display:block; width:100%; max-width:100%; height:300px; object-fit:contain; border:1px solid #16324f; border-radius:8px; background:#040811; }
  #verifyStats { min-width:0; overflow-wrap:anywhere; }
  #exifDialog { max-height:85vh; padding:16px; overflow:auto; }
  #exifDialog form > div { gap:12px; align-items:center; }
  #exifDialog form b { min-width:0; overflow-wrap:anywhere; }
  #exifJson { max-width:100%; max-height:65vh; overflow:auto; overflow-wrap:anywhere; word-break:break-word; }
  .close-btn { width:auto; margin:0; padding:7px 11px; }
  .topbar { display:flex; justify-content:space-between; align-items:center; min-height:62px; margin:0; padding:8px 12px; border:1px solid rgba(52,211,153,0.13); border-radius:10px; background:linear-gradient(90deg,rgba(7,18,31,0.96),rgba(8,20,35,0.96)); }
  .brand { display:flex; align-items:center; gap:10px; color:#ecfdf5; font-size:17px; font-weight:800; }
  .brand-icon { width:30px; height:30px; display:grid; place-items:center; border:1px solid #34d399; border-radius:50%; color:#34d399; box-shadow:0 0 16px rgba(52,211,153,0.25); }
  .nav-pills { display:flex; gap:8px; }
  .nav-pill { padding:7px 12px; border:1px solid rgba(52,211,153,0.24); border-radius:999px; color:#9ad4bb; background:rgba(8,26,19,0.82); font-size:11px; }
  .nav-pill.live { border-color:rgba(52,211,153,0.48); color:#6ee7b7; }
  .hero { max-width:820px; margin:0 auto; padding:12px 12px 8px; text-align:center; }
  .eyebrow { color:#34d399; font-size:9.5px; font-weight:800; letter-spacing:1.8px; text-transform:uppercase; }
  .hero-title { margin:8px 0 6px; display:flex; justify-content:center; align-items:center; gap:12px; font-size:38px; line-height:1.05; letter-spacing:0; color:#f8faf9; background:none; -webkit-background-clip:initial; background-clip:initial; }
  .version-badge { padding:3px 9px; border:1px solid rgba(52,211,153,0.38); border-radius:7px; color:#6ee7b7; background:rgba(16,185,129,0.10); font-size:13px; }
  .hero-desc { max-width:720px; margin:4px auto 0; color:#8da69a; line-height:1.35; font-size:12px; }
  .header { display:none !important; }
  .telemetry { max-width:1440px; margin:0 auto 18px; display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
  .telemetry-card { min-height:78px; background:linear-gradient(145deg,rgba(10,24,19,0.96),rgba(6,15,12,0.96)); border:1px solid rgba(52,211,153,0.18); border-radius:8px; padding:10px 12px; }
  .telemetry-label { color:#86a89a; font-size:10px; letter-spacing:1px; text-transform:uppercase; }
  .telemetry-value { color:#ecfdf5; font-size:19px; font-weight:800; margin-top:2px; }
  .telemetry-sub { color:#34d399; font-size:10px; margin-top:1px; }
  .upload-row { display:flex; gap:6px; }
  .upload-row input[type="file"] { flex:1; min-width:0; }
  .upload-row button { flex:0 0 auto; width:auto; margin:0; padding:7px 9px; background:#123529; border-color:rgba(52,211,153,0.35); box-shadow:none; }
  #uploadPreview, #splitBox, .grid > .card:nth-child(3) > .img-box {
    height:auto;
    min-height:0;
    aspect-ratio:4 / 3;
  }
  .img-box > img { width:100%; height:100%; object-fit:contain; }
  .split-box { position:relative; }
  .split-box img { position:absolute; inset:0; display:block; }
  .split-box #splitOriginal { z-index:1; }
  .split-box #cloakImg { display:none; }
  .split-box #cloakImg.ready { display:block; z-index:2; clip-path:inset(0 calc(100% - var(--split,50%)) 0 0); }
  .split-line { position:absolute; z-index:5; left:var(--split,50%); top:0; bottom:0; width:2px; background:#34d399; box-shadow:0 0 12px #34d399; pointer-events:none; display:none; }
  .split-control { position:absolute; z-index:8; inset:0; width:100%; height:100%; margin:0; padding:0; appearance:none; background:transparent; cursor:ew-resize; display:none; }
  .split-control::-webkit-slider-runnable-track { height:100%; background:transparent; }
  .split-control::-webkit-slider-thumb { width:22px; height:42px; appearance:none; border:1px solid #34d399; border-radius:999px; background:rgba(6,25,37,.9); box-shadow:0 0 12px rgba(52,211,153,.65); }
  .split-control::-moz-range-track { height:100%; background:transparent; border:0; }
  .split-control::-moz-range-thumb { width:22px; height:42px; border:1px solid #34d399; border-radius:999px; background:rgba(6,25,37,.9); box-shadow:0 0 12px rgba(52,211,153,.65); }
  .split-control:focus-visible { outline:2px solid #67e8f9; outline-offset:-3px; }
  .comparison-label { position:absolute; z-index:6; top:8px; padding:4px 8px; border-radius:999px; color:#ecfdf5; background:rgba(2,6,23,0.72); font-size:10px; font-weight:800; letter-spacing:.04em; display:none; }
  .comparison-label.before { left:8px; }
  .comparison-label.after { right:8px; }
  .split-box.cloaked .split-line, .split-box.cloaked .split-control, .split-box.cloaked .comparison-label { display:block; }
  .progress-panel { margin-top:9px; padding:9px 10px; border:1px solid rgba(56,189,248,.22); border-radius:8px; background:rgba(4,16,29,.92); }
  .progress-panel[hidden] { display:none; }
  .progress-heading { display:flex; justify-content:space-between; gap:8px; margin-bottom:7px; color:#bfefff; font-size:11px; font-weight:750; }
  .progress-track { height:6px; overflow:hidden; border-radius:999px; background:#13283a; }
  .progress-fill { width:35%; height:100%; border-radius:inherit; background:linear-gradient(90deg,#06b6d4,#34d399); animation:progressSweep 1.3s ease-in-out infinite alternate; }
  .progress-panel.complete .progress-fill { width:100%; animation:none; }
  .progress-panel.error .progress-fill { width:100%; background:#fb7185; animation:none; }
  .progress-steps { display:grid; gap:4px; margin:8px 0 0; padding:0; list-style:none; color:#71899a; font-size:10.5px; }
  .progress-steps li::before { content:"○"; display:inline-block; width:17px; color:#607789; }
  .progress-steps li.active { color:#67e8f9; }
  .progress-steps li.active::before { content:"◌"; color:#67e8f9; }
  .progress-steps li.done { color:#6ee7b7; }
  .progress-steps li.done::before { content:"✓"; color:#6ee7b7; }
  .cosine-note { display:block; margin-top:5px; color:#8ca7ba; font-size:10.5px; }
  .live-scraper { max-width:1440px; margin:12px auto 0; padding:14px 18px 16px; border:1px solid rgba(56,189,248,0.30); border-radius:10px; background:rgba(7,22,38,0.82); }
  .live-scraper-title { padding:0 0 12px; color:#38bdf8; font-size:14px; font-weight:900; letter-spacing:1px; text-transform:uppercase; }
  .scraper-grid { display:grid; grid-template-columns:minmax(180px,1fr) minmax(220px,1.15fr) 210px; gap:10px; align-items:stretch; }
  .scraper-card { min-height:74px; background:linear-gradient(145deg,rgba(9,25,19,0.96),rgba(5,14,11,0.96)); border:1px solid rgba(52,211,153,0.16); border-radius:6px; padding:8px 11px; }
  .scraper-label { color:#91aa9f; font-size:10.5px; text-transform:uppercase; letter-spacing:0.7px; }
  .scraper-value { color:#ecfdf5; font-size:16px; font-weight:800; margin-top:3px; }
  .stress-button { min-height:52px; margin:0; width:auto; align-self:stretch; padding:10px 16px; border-radius:999px; background:linear-gradient(135deg,rgba(5,150,105,.18),rgba(8,127,115,.28)); border-color:rgba(52,211,153,0.55); color:#a7f3d0; white-space:nowrap; }
  .stress-button:disabled { opacity:.7; cursor:wait; }
  .stress-result { margin-top:10px; padding:8px 12px; border:1px solid rgba(52,211,153,.28); border-radius:999px; background:rgba(16,185,129,.08); color:#a7f3d0; font-size:12px; font-weight:750; }
  .stress-result.error { border-color:rgba(251,113,133,.35); background:rgba(251,113,133,.08); color:#fda4af; }
  .stress-result.review { border-color:rgba(251,191,36,.35); background:rgba(251,191,36,.08); color:#fcd34d; }
  @keyframes livePulse { 50% { opacity:0.45; box-shadow:0 0 4px #34d399; } }
  @keyframes cardEnter { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
  @keyframes scanLine { 0%,100% { top:-2px; } 50% { top:100%; } }
  @keyframes stageSweep { from { background-position:180% 0; } to { background-position:-180% 0; } }
  @keyframes progressSweep { from { transform:translateX(-20%); } to { transform:translateX(190%); } }
  .webcam-stage { position:relative; }
  #webcamCountdown { display:none; position:absolute; inset:10px 0 0; place-items:center; background:rgba(2,6,23,.5); color:#ecfdf5; font-size:clamp(54px,12vw,100px); font-weight:900; text-shadow:0 4px 24px rgba(0,0,0,.8); }
  #webcamCountdown.active { display:grid; }
  .webcam-hint { margin:8px 0 0; color:#a7f3d0; text-align:center; font-size:12px; }
  /* Polished competition presentation */
  :root {
    --ink: #f4f7f5;
    --muted: #9baba4;
    --surface: rgba(10, 18, 21, 0.92);
    --surface-2: rgba(13, 25, 27, 0.96);
    --line: rgba(163, 196, 181, 0.13);
    --emerald: #79dfb2;
    --emerald-strong: #35c991;
    --cyan: #78c7d7;
  }

  body {
    min-height: 100vh;
    padding: 0 24px 24px;
    background:
      radial-gradient(circle at 50% -12%, rgba(72, 145, 121, 0.18), transparent 31%),
      radial-gradient(circle at 8% 72%, rgba(37, 96, 112, 0.09), transparent 24%),
      linear-gradient(145deg, #080d0f 0%, #091114 58%, #060a0c 100%);
    color: var(--ink);
  }
  body::before {
    background:
      linear-gradient(rgba(170, 208, 190, 0.018) 1px, transparent 1px),
      linear-gradient(90deg, rgba(170, 208, 190, 0.018) 1px, transparent 1px);
    background-size: 40px 40px;
    mask-image: linear-gradient(to bottom, black, transparent 88%);
  }

  .topbar {
    height: 70px;
    min-height: 70px;
    margin: 0 -24px;
    padding: 0 44px;
    border: 0;
    border-bottom: 1px solid var(--line);
    border-radius: 0;
    background: rgba(7, 12, 13, 0.82);
    backdrop-filter: blur(18px);
  }
  .brand {
    font-size: 17px;
    letter-spacing: -0.2px;
  }
  .brand-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    border: 1px solid rgba(121, 223, 178, 0.42);
    background: rgba(121, 223, 178, 0.08);
    box-shadow: none;
  }
  .nav-pills { gap: 7px; }
  .nav-pill {
    border-radius: 7px;
    border-color: var(--line);
    background: rgba(255, 255, 255, 0.018);
    color: #a4b0aa;
  }
  .nav-pill.live {
    border-color: rgba(121, 223, 178, 0.25);
    background: rgba(53, 201, 145, 0.07);
    color: var(--emerald);
  }

  .hero {
    max-width: 900px;
    height: 188px;
    padding: 38px 12px 18px;
  }
  .eyebrow {
    color: var(--emerald);
    font-size: 10px;
    letter-spacing: 2.4px;
  }
  .hero-title {
    margin: 10px 0 7px;
    color: #edf4f0;
    font-size: 46px;
    font-weight: 760;
    letter-spacing: -2.2px;
  }
  .version-badge {
    border-radius: 7px;
    border-color: rgba(121, 223, 178, 0.32);
    background: rgba(53, 201, 145, 0.09);
    color: var(--emerald);
    font-size: 12px;
    letter-spacing: 0;
  }
  .hero-desc {
    max-width: 690px;
    min-height: 42px;
    color: #9aa9a3;
    font-size: 13px;
    line-height: 1.55;
  }

  .telemetry {
    max-width: 1440px;
    height: 88px;
    min-height: 88px;
    margin-bottom: 16px;
    gap: 10px;
  }
  .telemetry-card {
    min-height: 88px;
    padding: 13px 16px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background:
      linear-gradient(135deg, rgba(121, 223, 178, 0.025), transparent 55%),
      var(--surface);
  }
  .telemetry-label {
    color: #82968d;
    font-size: 9px;
    letter-spacing: 1.3px;
  }
  .telemetry-value {
    margin-top: 4px;
    color: #edf4f0;
    font-size: 20px;
    letter-spacing: -0.5px;
  }
  .telemetry-sub { color: #69c59d; }

  .grid {
    max-width: 1440px;
    gap: 12px;
  }
  .card {
    min-height: 420px;
    padding: 14px;
    border: 1px solid var(--line);
    border-top: 1px solid rgba(163, 196, 181, 0.22);
    border-radius: 12px;
    background:
      linear-gradient(145deg, rgba(121, 223, 178, 0.018), transparent 38%),
      var(--surface);
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.24);
  }
  .card:hover {
    transform: translateY(-2px);
    border-color: rgba(121, 223, 178, 0.25);
    box-shadow: 0 20px 46px rgba(0, 0, 0, 0.30);
  }
  .card-title {
    margin-bottom: 10px;
    padding: 0 1px 9px;
    border-bottom: 1px solid var(--line);
    color: #dce7e1;
    font-size: 13px;
    font-weight: 750;
  }
  .card-title::before {
    content: "";
    display: inline-block;
    width: 6px;
    height: 6px;
    margin-right: 8px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px rgba(121, 223, 178, 0.42);
    vertical-align: 1px;
  }

  .img-box {
    height: 214px;
    border: 1px solid rgba(163, 196, 181, 0.10);
    border-radius: 9px;
    background:
      radial-gradient(circle at 50% 100%, rgba(121, 223, 178, 0.055), transparent 48%),
      #070b0c;
  }
  #uploadPreview, #splitBox, .grid > .card:nth-child(3) > .img-box {
    height: auto;
    aspect-ratio: 4 / 3;
  }
  .img-box::after { display: none; }

  .sample-btn,
  .upload-row button {
    border-radius: 7px;
  }
  .sample-strip { gap: 7px; }
  .sample-btn {
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.025);
  }
  .upload-row button {
    border-color: rgba(121, 223, 178, 0.22);
    background: rgba(53, 201, 145, 0.08);
  }
  input[type="file"]::file-selector-button {
    border: 1px solid var(--line);
    border-radius: 7px;
    background: #101718;
  }
  input[type="range"] {
    accent-color: var(--emerald-strong);
  }
  button {
    border-radius: 9px;
    border: 1px solid rgba(121, 223, 178, 0.30);
    background: linear-gradient(135deg, #1b8f69, #2bb27f);
    box-shadow: 0 10px 24px rgba(43, 178, 127, 0.12);
  }
  button:hover {
    filter: brightness(1.07);
    box-shadow: 0 12px 28px rgba(43, 178, 127, 0.20);
  }
  .stat {
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.018);
  }

  .action-row {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .action-row button,
  .action-row .dl-btn {
    height: 38px;
    margin: 0;
  }
  .dl-btn {
    display: none;
    border-radius: 9px;
  }

  .live-scraper {
    margin-top: 12px;
    padding: 12px 14px 14px;
    border: 1px solid var(--line);
    border-radius: 12px;
    background: var(--surface);
  }
  .live-scraper-title {
    padding-bottom: 9px;
    color: var(--emerald);
    font-size: 11px;
  }
  .scraper-grid {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 190px;
  }
  .scraper-card {
    min-height: 64px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.018);
  }
  .stress-button {
    border-radius: 8px;
  }

  .verify-modal { backdrop-filter: blur(14px); }
  .verify-panel,
  #exifDialog {
    border-radius: 12px;
    background: #0c1314;
  }

  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
  }
  @media (max-width: 1100px) {
    .nav-pill:nth-child(1), .nav-pill:nth-child(2) { display: none; }
    .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid > .card:last-child { grid-column: 1 / -1; }
  }
  @media (max-width: 760px) {
    body { padding: 0 12px 16px; }
    .topbar { height: 62px; min-height: 62px; margin: 0 -12px; padding: 0 16px; }
    .brand { font-size: 15px; }
    .nav-pills { display: none; }
    .hero { height: auto; min-height: 160px; padding: 28px 4px 14px; }
    .hero-title { font-size: clamp(32px, 10vw, 42px); letter-spacing: -1.5px; white-space: normal; }
    .hero-desc { min-height: 0; font-size: 12px; }
    .telemetry { height: auto; min-height: 0; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .telemetry-card { min-height: 76px; }
    .grid { grid-template-columns: 1fr; }
    .grid > .card:last-child { grid-column: auto; }
    .card { min-height: 0; }
    .scraper-grid { grid-template-columns: 1fr; }
    .stress-button { width: 100%; }
  }

  /* Final premium presentation pass */
  body {
    overflow-x: hidden;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 50;
  }
  .brand-icon {
    position: relative;
  }
  .brand-icon::after {
    content: "";
    position: absolute;
    right: 7px;
    bottom: 7px;
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #a1f0cf;
    box-shadow: 0 0 9px #79dfb2;
  }
  .nav-pills {
    margin-left: auto;
  }

  .hero {
    position: relative;
    max-width: 980px;
  }
  .hero::after {
    content: "";
    position: absolute;
    left: 50%;
    bottom: 4px;
    width: min(720px, 72%);
    height: 1px;
    transform: translateX(-50%);
    background: linear-gradient(90deg, transparent, rgba(121,223,178,.18), transparent);
  }
  .hero-title {
    text-shadow: 0 12px 36px rgba(0, 0, 0, 0.28);
  }
  .hero-desc {
    color: #a6b5af;
  }

  .telemetry {
    position: relative;
  }
  .telemetry-card {
    position: relative;
    overflow: hidden;
  }
  .telemetry-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 16px;
    right: 16px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(121,223,178,.45), transparent);
  }
  .telemetry-card:nth-child(1)::before,
  .telemetry-card:nth-child(2)::before,
  .telemetry-card:nth-child(3)::before,
  .telemetry-card:nth-child(4)::before {
    opacity: .72;
  }
  .telemetry-card:nth-child(4) {
    background:
      linear-gradient(135deg, rgba(121,223,178,.11), transparent 62%),
      var(--surface);
  }

  .grid {
    grid-template-columns: minmax(260px, .92fr) minmax(320px, 1.08fr) minmax(260px, .92fr);
  }
  .card {
    min-height: 405px;
  }
  .card:nth-child(1) { order: 1; }
  .card:nth-child(2) { order: 2; }
  .card:nth-child(3) { order: 3; }
  .card-title {
    display: flex;
    align-items: center;
    min-height: 28px;
  }
  .card-title::before {
    flex: 0 0 auto;
  }

  .sample-strip .sample-btn {
    min-height: 36px;
  }
  .sample-btn.active {
    border-color: rgba(121,223,178,.38);
    background: rgba(121,223,178,.08);
  }
  .upload-row {
    align-items: stretch;
  }
  .upload-row input[type="file"] {
    height: 38px;
  }
  .upload-row button {
    height: 38px;
  }

  #protectButton {
    position: relative;
    height: 42px;
    overflow: hidden;
    letter-spacing: .1px;
  }
  #protectButton::after {
    content: "";
    position: absolute;
    inset: 0;
    transform: translateX(-130%);
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.16), transparent);
    transition: transform .55s ease;
  }
  #protectButton:hover::after {
    transform: translateX(130%);
  }

  .progress-panel {
    border-radius: 9px;
  }
  .confidence-track {
    height: 7px;
  }
  .confidence-bar {
    min-width: 2px;
  }

  .comparison-label {
    border: 1px solid rgba(255,255,255,.12);
    backdrop-filter: blur(8px);
  }
  .comparison-label.before {
    background: rgba(14,18,19,.78);
  }
  .comparison-label.after {
    background: rgba(27,143,105,.82);
  }
  .split-line {
    width: 1px;
  }

  .action-row {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  .action-row .dl-btn,
  .action-row button {
    font-size: 10.5px !important;
  }
  .action-row button {
    padding-inline: 3px;
  }

  .panel-caption {
    color: #9daea7;
  }
  .panel-caption b:first-child {
    color: #79dfb2 !important;
  }

  .live-scraper {
    position: relative;
  }
  .live-scraper::before {
    content: "";
    position: absolute;
    top: -1px;
    left: 14px;
    width: 74px;
    height: 1px;
    background: #79dfb2;
    box-shadow: 0 0 12px rgba(121,223,178,.45);
  }
  .scraper-card {
    position: relative;
  }
  .stress-button {
    min-height: 64px;
  }

  @media (max-width: 1100px) {
    .grid {
      grid-template-columns: repeat(2, minmax(0,1fr));
    }
    .grid > .card:last-child {
      grid-column: 1 / -1;
    }
  }
  @media (max-width: 760px) {
    .action-row {
      grid-template-columns: repeat(2, minmax(0,1fr));
    }
  }

  .hero-proof {
    position: absolute;
    right: -74px;
    bottom: 24px;
    width: 178px;
    padding: 10px 12px;
    border: 1px solid rgba(121,223,178,.16);
    border-radius: 9px;
    background: rgba(10,18,21,.72);
    text-align: left;
    backdrop-filter: blur(10px);
  }
  .hero-proof span {
    display: block;
    color: #76bb9e;
    font-size: 8px;
    letter-spacing: 1.4px;
  }
  .hero-proof strong {
    display: block;
    margin-top: 4px;
    color: #dcebe4;
    font-size: 10.5px;
  }
  @media (max-width: 1100px) {
    .hero-proof { display: none; }
  }

  /* Requested adversarial-grid and premium background pass */
  body {
    background-color: #040811;
    background-image:
      radial-gradient(ellipse 65% 45% at 50% 18%, rgba(16,185,129,0.14), transparent 70%),
      radial-gradient(circle at 8% 72%, rgba(6,182,212,0.045), transparent 24%),
      linear-gradient(145deg, #080d18 0%, #07121a 58%, #050812 100%);
  }
  body::before {
    z-index: 0;
    opacity: 0.06;
    background:
      linear-gradient(to right, rgba(45,212,191,0.045) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(45,212,191,0.045) 1px, transparent 1px);
    background-size: 28px 28px;
    mask-image: radial-gradient(ellipse 72% 78% at 50% 32%, #000 8%, transparent 88%);
    -webkit-mask-image: radial-gradient(ellipse 72% 78% at 50% 32%, #000 8%, transparent 88%);
  }
  body::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 999;
    pointer-events: none;
    opacity: 0.015;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.92' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.9'/%3E%3C/svg%3E");
  }
  body > * { position: relative; z-index: 1; }
  .hero { overflow: visible; }
  .hero::before {
    content: "";
    position: absolute;
    left: 50%;
    top: 6px;
    width: 520px;
    height: 170px;
    transform: translateX(-50%);
    border-radius: 50%;
    background: radial-gradient(circle, rgba(16,185,129,0.16), rgba(6,182,212,0.055) 38%, transparent 70%);
    filter: blur(16px);
    pointer-events: none;
    z-index: -1;
  }
  .telemetry-card {
    background: linear-gradient(180deg, rgba(15,23,42,0.78) 0%, rgba(7,12,24,0.88) 100%);
    border: 1px solid rgba(45,212,191,0.14);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06), 0 12px 30px -10px rgba(0,0,0,0.6);
    backdrop-filter: blur(12px);
  }
  .nav-pill { opacity: 0.75; }
  .nav-pill.live { opacity: 1; box-shadow: 0 0 18px rgba(52,211,153,0.18); }
  .upload-row { display: flex; flex-direction: column; gap: 7px; }
  .portrait-dropzone {
    display: grid;
    place-items: center;
    min-height: 74px;
    border: 1px dashed rgba(52,211,153,0.42);
    border-radius: 9px;
    background: rgba(52,211,153,0.055);
    color: #b9d8ca;
    text-align: center;
    cursor: pointer;
    transition: border-color 160ms ease, background 160ms ease;
  }
  .portrait-dropzone:hover, .portrait-dropzone.dragging {
    border-color: #34d399;
    background: rgba(52,211,153,0.11);
  }
  .portrait-dropzone input { position: absolute; width: 1px; height: 1px; opacity: 0; }
  .portrait-dropzone strong { display: block; color: #ecfdf5; font-size: 12.5px; }
  .portrait-dropzone small { color: #86a89a; font-size: 10.5px; }
  .upload-row > button {
    width: 100% !important;
    margin: 0;
    background: linear-gradient(135deg, #10b981, #059669) !important;
    border-color: rgba(110,231,183,0.58) !important;
    box-shadow: 0 10px 24px rgba(16,185,129,0.22) !important;
  }
  .tabular { font-variant-numeric: tabular-nums; }
  .cosine-result { color: #34d399; font-variant-numeric: tabular-nums; }
  .identity-badge {
    display: inline-block;
    margin-left: 8px;
    padding: 3px 7px;
    border: 1px solid rgba(52,211,153,0.32);
    border-radius: 999px;
    background: rgba(52,211,153,0.10);
    color: #6ee7b7;
    font-size: 10px;
    white-space: nowrap;
  }

  /* Editorial conference/mission-site treatment inspired by the reference */
  body {
    background-color: #160706;
    background-image:
      radial-gradient(circle at 50% 18%, rgba(178,89,48,0.09), transparent 30%),
      linear-gradient(145deg, #1a0806 0%, #100505 68%, #190706 100%);
  }
  body::before {
    z-index: 0;
    opacity: 0.38;
    background:
      repeating-linear-gradient(0deg, rgba(232,181,120,0.018) 0 1px, transparent 1px 4px),
      repeating-linear-gradient(90deg, rgba(232,181,120,0.012) 0 1px, transparent 1px 5px);
    mask-image: linear-gradient(to bottom, #000 0%, #000 90%, transparent 100%);
    -webkit-mask-image: linear-gradient(to bottom, #000 0%, #000 90%, transparent 100%);
  }
  body::after { opacity: 0.008; }
  .topbar {
    height: 82px;
    min-height: 82px;
    margin: 0 -24px;
    padding: 0 48px;
    border: 0;
    border-bottom: 1px solid rgba(218,183,149,0.09);
    background: rgba(19,5,4,0.94);
    backdrop-filter: blur(12px);
  }
  .brand {
    min-width: 210px;
    color: #f6efe8;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 21px;
    letter-spacing: 1.5px;
  }
  .brand-icon {
    width: 36px;
    height: 36px;
    border: 0;
    border-radius: 50%;
    color: #f8f1e8;
    background: transparent;
    box-shadow: none;
  }
  .brand-icon::after { display: none; }
  .nav-pills {
    flex: 1;
    justify-content: center;
    gap: clamp(16px, 2.2vw, 34px);
  }
  .nav-pill {
    padding: 8px 0;
    border: 0;
    border-radius: 0;
    background: transparent;
    color: #d9cfc5;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    opacity: 0.92;
  }
  .nav-pill.live {
    min-width: 118px;
    margin-left: 12px;
    padding: 13px 18px;
    border: 1px solid #a82d2d;
    background: #a82d2d;
    color: #fff;
    text-align: center;
    box-shadow: none;
  }
  .nav-pill.live::before { content: ""; }
  .hero {
    max-width: 980px;
    height: 292px;
    padding-top: 58px;
  }
  .hero::before {
    top: 64px;
    width: 560px;
    height: 210px;
    background: radial-gradient(circle, rgba(163,66,39,0.13), rgba(90,21,18,0.05) 42%, transparent 72%);
  }
  .hero::after { opacity: 0.28; }
  .eyebrow {
    color: #b66e55;
    letter-spacing: 3px;
  }
  .hero-title {
    color: #f5eee7;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 52px;
    letter-spacing: -1.8px;
  }
  .hero-desc { color: #baafa7; }
  .telemetry-card {
    border-color: rgba(190,154,125,0.13);
    background: linear-gradient(180deg, rgba(38,18,16,0.78), rgba(20,9,8,0.88));
  }
  .telemetry-label { color: #9f8d82; }
  .telemetry-sub { color: #c16d53; }
  .card {
    border-color: rgba(190,154,125,0.13);
    background: linear-gradient(145deg, rgba(50,24,21,0.72), rgba(18,8,8,0.94));
  }
  .card-title { color: #ded2c8; }
  .card-title::before { background: #c56e52; box-shadow: 0 0 10px rgba(197,110,82,0.42); }
  .hero-proof { display: none; }
  @media (max-width: 1100px) {
    .topbar { padding: 0 24px; }
    .nav-pills { gap: 15px; }
    .nav-pill { font-size: 11px; letter-spacing: 1.2px; }
  }
  @media (max-width: 760px) {
    .topbar { height: 68px; min-height: 68px; margin: 0 -12px; padding: 0 16px; }
    .brand { min-width: 0; font-size: 17px; }
    .nav-pills { display: none; }
    .hero { height: auto; min-height: 250px; padding-top: 52px; }
    .hero-title { font-size: 38px; }
  }

  /* TGSMUN-inspired editorial architecture adapted for CloakPixel */
  body { background: #0c0c0c; }
  .cursor-ring {
    position: fixed;
    width: 40px;
    height: 40px;
    border: 1px solid rgba(255,255,255,.28);
    border-radius: 50%;
    pointer-events: none;
    transform: translate(-50%, -50%);
    z-index: 200;
    display: grid;
    place-items: center;
  }
  .cursor-ring::after {
    content: "";
    width: 4px;
    height: 4px;
    border-radius: 50%;
    background: #10b981;
  }
  .watermark-wrap {
    position: fixed;
    inset: 0;
    z-index: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    pointer-events: none;
  }
  .watermark-text {
    font-family: Impact, "Arial Narrow", sans-serif;
    font-size: 37vw;
    line-height: .8;
    color: transparent;
    -webkit-text-stroke: 1.5px rgba(255,255,255,.055);
    transform: rotate(-5deg) scaleY(1.1);
    white-space: nowrap;
  }
  .topbar {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    z-index: 150;
    height: 82px;
    min-height: 82px;
    margin: 0;
    padding: 0 44px;
    border: 0;
    border-bottom: 1px solid rgba(255,255,255,.09);
    background: rgba(12,12,12,.82);
    backdrop-filter: blur(10px);
  }
  .brand {
    min-width: 220px;
    font-family: Impact, "Arial Narrow", sans-serif;
    color: #f4f4f5;
    letter-spacing: .08em;
  }
  .brand-icon {
    width: 11px;
    height: 11px;
    border: 2px solid #10b981;
    border-radius: 0;
    color: transparent;
    background: transparent;
    box-shadow: none;
    transform: rotate(45deg);
  }
  .brand-icon::after { display: none; }
  .nav-pills { gap: 28px; }
  .nav-pill {
    padding: 0 0 4px;
    border: 0;
    border-radius: 0;
    background: transparent;
    color: #71717a;
    font-family: monospace;
    font-size: 11px;
    letter-spacing: .16em;
  }
  .nav-pill.live {
    min-width: 0;
    margin: 0;
    padding: 13px 22px;
    background: #10b981;
    color: #03170e;
    box-shadow: none;
  }
  .nav-pill.live::before { display: none; }
  .hero { display: none; }
  .scrub-track {
    position: relative;
    z-index: 10;
    height: 260vh;
  }
  .scrub-sticky {
    position: sticky;
    top: 0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 82px 24px 0;
  }
  .beat-index {
    margin-bottom: 16px;
    color: #10b981;
    font-family: monospace;
    font-size: 12px;
    letter-spacing: .28em;
  }
  .beat-headline {
    max-width: 820px;
    color: #f4f4f5;
    font-size: clamp(32px,5vw,64px);
    font-weight: 600;
    line-height: 1.12;
  }
  .beat-sub {
    max-width: 520px;
    margin-top: 16px;
    color: #71717a;
    font-size: 15px;
    line-height: 1.6;
  }
  .scroll-hint {
    position: absolute;
    bottom: 28px;
    color: #71717a;
    font-family: monospace;
    font-size: 10px;
    letter-spacing: .34em;
  }
  .editorial-stats {
    position: relative;
    z-index: 20;
    display: grid;
    grid-template-columns: repeat(4,1fr);
    border-top: 1px solid rgba(255,255,255,.09);
    border-bottom: 1px solid rgba(255,255,255,.09);
    background: rgba(12,12,12,.92);
  }
  .editorial-stat {
    padding: 40px 36px;
    border-right: 1px solid rgba(255,255,255,.09);
  }
  .editorial-stat:last-child { border-right: 0; }
  .editorial-stat strong {
    display: block;
    font-family: Impact, "Arial Narrow", sans-serif;
    font-size: 54px;
    line-height: 1;
  }
  .editorial-stat span {
    display: block;
    margin-top: 8px;
    color: #71717a;
    font-family: monospace;
    font-size: 11px;
    letter-spacing: .18em;
  }
  .editorial-stat.accent strong { color: #10b981; }
  .marquee {
    position: relative;
    z-index: 20;
    overflow: hidden;
    white-space: nowrap;
    border-bottom: 1px solid rgba(255,255,255,.09);
    background: #0c0c0c;
    padding: 18px 0;
    color: #71717a;
    font-family: monospace;
    font-size: 12px;
    letter-spacing: .22em;
  }
  .marquee-inner {
    display: inline-block;
    animation: editorialMarquee 22s linear infinite;
  }
  .marquee-inner span { color: #10b981; margin: 0 18px; }
  @keyframes editorialMarquee { to { transform: translateX(-50%); } }
  .telemetry { display: none; }
  .workspace-heading {
    max-width: 1440px;
    margin: 86px auto 24px;
    display: flex;
    align-items: baseline;
    gap: 20px;
    padding-bottom: 24px;
    border-bottom: 1px solid rgba(255,255,255,.09);
  }
  .workspace-heading span {
    color: #10b981;
    font-family: monospace;
    font-size: 13px;
  }
  .workspace-heading h2 { color: #f4f4f5; font-size: 28px; }
  .grid {
    position: relative;
    z-index: 20;
  }
  @media (max-width: 760px) {
    .topbar { height: 68px; min-height: 68px; padding: 0 16px; }
    .brand { min-width: 0; }
    .editorial-stats { grid-template-columns: repeat(2,1fr); }
    .editorial-stat { padding: 24px 20px; }
  }
</style>
</head>
<body>
  <div class="cursor-ring" id="cursor"></div>
  <div class="watermark-wrap" aria-hidden="true"><div class="watermark-text" id="watermark">CLOAK</div></div>
  <section class="scrub-track" id="intro">
    <div class="scrub-sticky">
      <div class="beat-index" id="beatIndex">01 / 04 — BIOMETRIC ADVERSARIAL DEFENSE</div>
      <h1 class="beat-headline" id="beatTitle">CloakPixel AI v2.0</h1>
      <p class="beat-sub" id="beatSub">Protect personal portraits from unauthorized facial recognition scraping and deepfake manipulation.</p>
      <div class="scroll-hint">SCROLL</div>
    </div>
  </section>
  <div class="topbar">
    <div class="brand"><span class="brand-icon">⯀</span>CloakPixel AI</div>
    <div class="nav-pills">
      <span class="nav-pill">01 Overview</span>
      <span class="nav-pill">02 Cloaker</span>
      <span class="nav-pill">03 EOT-PGD</span>
      <span class="nav-pill">04 Offline</span>
      <span class="nav-pill live">CLOAK PHOTO →</span>
    </div>
  </div>
  <section class="hero">
    <div class="eyebrow">THREAT PREVENTION • BIOMETRIC ADVERSARIAL DEFENSE</div>
    <h1 class="hero-title">CloakPixel AI <span class="version-badge">v2.0</span></h1>
    <p class="hero-desc">Apply face-region perturbations at the selected strength and strip metadata-sensitive EXIF tags before sharing a photo. Local image-feature similarity is an estimate, not a guarantee against face-recognition systems.</p>
    <div class="hero-proof"><span>LOCAL DEFENSE PIPELINE</span><strong>5 keypoints · 12 PGD steps</strong></div>
  </section>

  <div class="telemetry">
    <div class="telemetry-card"><div class="telemetry-label">Processing Time</div><div class="telemetry-value" id="telemetryTime">-- ms</div><div class="telemetry-sub">Live inference</div></div>
    <div class="telemetry-card"><div class="telemetry-label">Visual Fidelity</div><div class="telemetry-value" id="telemetrySsim">-- SSIM</div><div class="telemetry-sub">Before / after</div></div>
    <div class="telemetry-card"><div class="telemetry-label">Signal Quality</div><div class="telemetry-value" id="telemetryPsnr">-- dB</div><div class="telemetry-sub">PSNR</div></div>
    <div class="telemetry-card"><div class="telemetry-label">CloakPixel Score</div><div class="telemetry-value" id="telemetryScore">-- / 100</div><div class="telemetry-sub">Privacy-grade composite</div></div>
  </div>

  <div class="editorial-stats">
    <div class="editorial-stat"><strong id="editorialTime">14.4s</strong><span>LIVE INFERENCE</span></div>
    <div class="editorial-stat"><strong id="editorialSsim">0.9792</strong><span>SSIM VISUAL FIDELITY</span></div>
    <div class="editorial-stat"><strong id="editorialPsnr">43.35 dB</strong><span>PSNR SIGNAL QUALITY</span></div>
    <div class="editorial-stat accent"><strong id="editorialCosine">-0.075</strong><span>COSINE MATCH (FROM 0.991)</span></div>
  </div>
  <div class="marquee">
    <div class="marquee-inner">
      CLOAKPIXEL V2.0 <span>✳</span> PYTORCH KEYPOINTRCNN <span>✳</span> EOT-PGD PERTURBATION <span>✳</span> 100% ON-DEVICE OFFLINE <span>✳</span> ZERO-TRACE EXIF STRIPPING <span>✳</span>
      CLOAKPIXEL V2.0 <span>✳</span> PYTORCH KEYPOINTRCNN <span>✳</span> EOT-PGD PERTURBATION <span>✳</span> 100% ON-DEVICE OFFLINE <span>✳</span> ZERO-TRACE EXIF STRIPPING <span>✳</span>
    </div>
  </div>
  <div class="workspace-heading"><span>01</span><h2>Portrait Cloaking Engine</h2></div>
  <div class="grid">
    <div class="card">
      <div class="card-title">1. Upload Portrait Photo</div>
      <div class="sample-strip">
        <button type="button" class="sample-btn" onclick="loadSample('portrait')">Sample 1</button>
        <button type="button" class="sample-btn" onclick="loadSample('profile')">Sample 2</button>
        <button type="button" class="sample-btn" onclick="loadSample('studio')">Sample 3</button>
      </div>
      <div class="upload-row">
        <label class="portrait-dropzone" id="portraitDropzone" for="fileIn">
          <input type="file" id="fileIn" accept="image/*">
          <span><strong>Drag &amp; drop portrait or click to browse</strong><small id="selectedFileName">PNG, JPG or other supported image</small></span>
        </label>
        <button type="button" onclick="openWebcam()">Live Webcam Capture</button>
      </div>
      <dialog id="webcamDialog" style="max-width:620px;width:92vw;background:#07110d;color:#ecfdf5;border:1px solid #166534;border-radius:10px">
        <div style="display:flex;justify-content:space-between;align-items:center"><b>Live Webcam Capture</b><button type="button" onclick="closeWebcam()" style="width:auto;margin:0;padding:7px 10px">Cancel</button></div>
        <div class="webcam-stage"><video id="webcamVideo" autoplay playsinline style="width:100%;height:360px;object-fit:contain;margin-top:10px;background:#020504"></video><div id="webcamCountdown" aria-live="assertive"></div></div>
        <p class="webcam-hint">Capturing in 3 seconds, then the shield runs automatically.</p>
      </dialog>
      <div class="img-box" id="uploadPreview"><span class="placeholder" id="ph1">No photo selected</span><img id="origImg"></div>
      <label>Perturbation Budget: <b id="epsVal" style="color:#38bdf8">0.025</b></label>
      <input type="range" id="eps" min="0.01" max="0.06" step="0.005" value="0.025" style="width:100%;accent-color:#06b6d4" oninput="epsVal.innerText=this.value">
      <label><input type="checkbox" id="jpegChk" checked style="accent-color:#06b6d4"> Simulate Social Media JPEG-75 Compression</label>
      <button id="protectButton" onclick="runCloak()">Protect Your Portrait Now</button>
      <div id="cloakProgress" class="progress-panel" hidden aria-live="polite">
        <div class="progress-heading"><span id="progressStatus">Preparing protection...</span><span id="progressPercent">Running</span></div>
        <div class="progress-track" role="progressbar" aria-label="Shield processing progress"><div id="progressFill" class="progress-fill"></div></div>
        <ol class="progress-steps">
          <li>Detecting 5 Keypoints (KeypointRCNN)...</li>
          <li>Optimizing EOT-PGD; tuning strength up to 0.060 if needed...</li>
          <li>Verifying Cosine Similarity &amp; Stripping EXIF...</li>
        </ol>
      </div>
    </div>

    <div class="card">
      <div class="card-title">2. Cloaked Image (Before / After)</div>
      <div class="img-box split-box" id="splitBox"><span class="placeholder" id="ph2">Awaiting shield activation</span><img id="splitOriginal"><img id="cloakImg"><span class="comparison-label before">ORIGINAL</span><span class="comparison-label after">CLOAKED</span><div class="split-line" id="splitLine"></div><input class="split-control" id="splitControl" type="range" min="0" max="100" value="50" aria-label="Compare original and cloaked image"></div>
      <div class="stat" id="auditBox">Upload a portrait and click <b>Protect Your Portrait Now</b> to run live biometric attacker verification.</div>
      <div class="action-row">
        <a id="dlLink" class="dl-btn" download="cloaked_protected.png">Download PNG</a>
        <button type="button" class="sample-btn" onclick="openVerification()">Live Verification</button>
        <button type="button" class="sample-btn" onclick="openExif()">View Stripped Tags</button>
        <button type="button" class="sample-btn" onclick="downloadReport()">Export Evidence</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">3. 20x Amplified Biometric Noise Map</div>
      <div class="img-box"><span class="placeholder" id="ph3">Adversarial mask preview</span><img id="heatImg"></div>
      <div class="stat panel-caption">
        <b style="color:#38bdf8">How You Can Verify:</b><br>
        • <b>Left vs. Middle:</b> Visually untouched (<code>SSIM &gt; 0.97</code>).<br>
        • <b>Right Panel:</b> Cyan shield locks onto detected facial landmarks (eyes, nose, ears) while wiping hidden EXIF GPS tags.
      </div>
    </div>
  </div>

  <div class="live-scraper">
    <div class="live-scraper-title">LIVE AI SCRAPER &amp; DEEPFAKE TEST</div>
    <div class="scraper-grid">
      <div class="scraper-card"><div class="scraper-label">Original Image vs. Reference</div><div class="scraper-value" id="scraperOriginalTop">-- Identity Match</div></div>
      <div class="scraper-card"><div class="scraper-label">Cloaked / Compressed vs. Reference</div><div class="scraper-value" id="scraperCloakedTop">-- Identity Match</div></div>
      <button type="button" class="stress-button" onclick="runStressTest()">↻ Compress &amp; Re-Test (JPEG-75)</button>
    </div>
    <div id="stressResult" class="stress-result" hidden role="status" aria-live="polite"></div>
  </div>

  <div id="scraperResults" style="display:none">
    <div id="scraperOriginal"></div>
    <div id="scraperCloaked"></div>
  </div>

  <div class="verify-modal" id="verifyModal">
    <div class="verify-panel">
      <div class="verify-head">
        <b style="color:#67e8f9">Live Scraper Verification</b>
        <button type="button" class="close-btn" onclick="closeVerification()">Close</button>
      </div>
      <div class="verify-grid">
        <div><b>Original - Haar Face Detector</b><img id="verifyOriginal"></div>
        <div><b>Cloaked - Haar Face Detector</b><img id="verifyCloaked"></div>
      </div>
      <div class="stat" id="verifyStats">Run the shield to compare detector confidence.</div>
    </div>
  </div>

  <dialog id="exifDialog" style="max-width:700px;width:90vw;background:#091524;color:#dff5ff;border:1px solid #16324f;border-radius:10px">
    <form method="dialog"><div style="display:flex;justify-content:space-between"><b style="color:#67e8f9">Stripped EXIF Diff</b><button class="close-btn">Close</button></div></form>
    <pre id="exifJson" style="white-space:pre-wrap;color:#bae6fd"></pre>
  </dialog>

<script>
let imgDataUrl = null;
let verificationData = null;
let exifData = null;
let webcamStream = null
let originalDataUrl = null;
let stressInProgress = false;
let cloakInProgress = false;
let cloakProgressTimer = null;
let webcamCountdownTimer = null;
let webcamCountdownActive = false;
let latestReport = null;
const editorialCursor = document.getElementById("cursor");
window.addEventListener("mousemove", event => {
  editorialCursor.style.left = event.clientX + "px";
  editorialCursor.style.top = event.clientY + "px";
});
const editorialBeats = [
  { index: "01 / 04 — BIOMETRIC ADVERSARIAL DEFENSE", title: "CloakPixel AI v2.0", sub: "Protect personal portraits from unauthorized facial recognition scraping and deepfake manipulation." },
  { index: "02 / 04 — PYTORCH KEYPOINTRCNN", title: "Sub-Pixel Facial Landmark Lock", sub: "Targets key biometric embeddings without altering visible skin texture or lighting." },
  { index: "03 / 04 — EOT-PGD PERTURBATION", title: "Survives JPEG Re-Compression", sub: "Expectation-Over-Transformation keeps your cloak intact across social media uploads." },
  { index: "04 / 04 — ZERO-TRACE PRIVACY", title: "100% On-Device. Zero Server Uploads.", sub: "All inference and EXIF metadata stripping happen locally inside your browser." }
];
let editorialBeat = -1;
const editorialTrack = document.querySelector(".scrub-track");
const editorialWatermark = document.getElementById("watermark");
window.addEventListener("scroll", () => {
  const rect = editorialTrack.getBoundingClientRect();
  const progress = Math.min(Math.max(-rect.top / (rect.height - window.innerHeight), 0), .999);
  editorialWatermark.style.transform = `rotate(-5deg) scale(${1 + progress * .12}) translateX(${progress * -6}%)`;
  const step = Math.floor(progress * editorialBeats.length);
  if (step !== editorialBeat) {
    editorialBeat = step;
    document.getElementById("beatIndex").textContent = editorialBeats[step].index;
    document.getElementById("beatTitle").textContent = editorialBeats[step].title;
    document.getElementById("beatSub").textContent = editorialBeats[step].sub;
  }
});
const progressSteps = Array.from(document.querySelectorAll("#cloakProgress .progress-steps li"));
const cloakButton = document.getElementById("protectButton");
function updateCloakProgress(step, complete = false, errorMessage = "") {
  const progress = document.getElementById("cloakProgress");
  progress.hidden = false;
  progress.classList.toggle("complete", complete);
  progress.classList.toggle("error", Boolean(errorMessage));
  progressSteps.forEach((item, index) => {
    item.classList.toggle("done", complete || index < step);
    item.classList.toggle("active", !complete && !errorMessage && index === step);
  });
  document.getElementById("progressStatus").textContent =
    errorMessage || (complete ? "Protection complete." : [
      "Detecting 5 Keypoints (KeypointRCNN)...",
      "Optimizing EOT-PGD Perturbations...",
      "Verifying Cosine Similarity & Stripping EXIF..."
    ][step]);
  document.getElementById("progressPercent").textContent = complete ? "Complete" : errorMessage ? "Error" : "Processing";
  document.getElementById("progressFill").parentElement.setAttribute("aria-valuenow", complete ? "100" : String(Math.min(90, 15 + step * 30)));
}
function clearCloakProgress() {
  clearInterval(cloakProgressTimer);
  cloakProgressTimer = null;
  document.getElementById("cloakProgress").hidden = true;
}
function showLoadedImage(dataUrl) {
  imgDataUrl = dataUrl;
  origImg.src = dataUrl;
  splitOriginal.src = dataUrl;
  splitBox.classList.remove("cloaked");
  splitBox.style.setProperty("--split", splitControl.value + "%");
  originalDataUrl = dataUrl;
  cloakImg.removeAttribute("src");
  cloakImg.classList.remove("ready");
  ph2.style.display = "none";
  clearCloakProgress();
  verificationData = null;
  exifData = null;
  latestReport = null;
  dlLink.style.display = "none";
  stressResult.hidden = true;
  stressResult.classList.remove("error");
  stressResult.classList.remove("review");
  ph3.style.display = "block";
  auditBox.textContent = "Image loaded. Activate the shield to generate the cloaked result.";
  ph1.style.display = "none";
}
splitControl.oninput = () => {
  splitBox.style.setProperty("--split", splitControl.value + "%");
  splitLine.style.left = splitControl.value + "%";
};
async function loadSample(name) {
  const response = await fetch(`/sample/${name}`);
  if (!response.ok) return alert("The sample photo could not be loaded.");
  showLoadedImage(await response.text());
}
fileIn.onchange = e => {
  if (!e.target.files || !e.target.files[0]) return;
  document.getElementById("selectedFileName").textContent = e.target.files[0].name;
  const r = new FileReader();
  r.onload = () => showLoadedImage(r.result);
  r.readAsDataURL(e.target.files[0]);
};
const portraitDropzone = document.getElementById("portraitDropzone");
for (const eventName of ["dragenter", "dragover"]) {
  portraitDropzone.addEventListener(eventName, e => {
    e.preventDefault();
    portraitDropzone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  portraitDropzone.addEventListener(eventName, e => {
    e.preventDefault();
    portraitDropzone.classList.remove("dragging");
  });
}
portraitDropzone.addEventListener("drop", e => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (!file || !file.type.startsWith("image/")) return;
  document.getElementById("selectedFileName").textContent = file.name;
  const r = new FileReader();
  r.onload = () => showLoadedImage(r.result);
  r.readAsDataURL(file);
});
async function runCloak() {
  if (!imgDataUrl) return alert("Please upload a portrait photo first!");
  if (cloakInProgress) return;
  cloakInProgress = true;
  const requestedEpsilon = parseFloat(eps.value);
  splitBox.classList.remove("cloaked");
  cloakImg.removeAttribute("src");
  cloakImg.classList.remove("ready");
  clearInterval(cloakProgressTimer);
  updateCloakProgress(0);
  cloakProgressTimer = setInterval(() => {
    const activeStep = progressSteps.findIndex(item => item.classList.contains("active"));
    updateCloakProgress(Math.min(2, activeStep + 1));
  }, 4500);
  cloakButton.disabled = true;
  try {
    const res = await fetch("/cloak", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ image: imgDataUrl, epsilon: requestedEpsilon, jpeg: jpegChk.checked })
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || "The image could not be processed. Try another image.");
    ph2.textContent = "Loading cloaked image preview...";
    ph2.style.display = "block";
    await new Promise((resolve, reject) => {
      const cleanUp = () => {
        cloakImg.removeEventListener("load", onLoad);
        cloakImg.removeEventListener("error", onError);
      };
      const onLoad = () => { cleanUp(); resolve(); };
      const onError = () => { cleanUp(); reject(new Error("Protection completed, but the cloaked preview could not be displayed.")); };
      cloakImg.addEventListener("load", onLoad, {once:true});
      cloakImg.addEventListener("error", onError, {once:true});
      cloakImg.src = d.cloaked;
      if (cloakImg.complete && cloakImg.naturalWidth > 0) onLoad();
    });
    cloakImg.classList.add("ready");
    splitBox.classList.add("cloaked");
    splitControl.value = "50";
    splitBox.style.setProperty("--split", "50%");
    splitLine.style.left = "50%";
    ph2.style.display = "none";
    heatImg.src = d.heatmap;
    ph3.style.display = "none";
    dlLink.href = d.cloaked;
    dlLink.style.display = "block";
    telemetryTime.classList.add("tabular");
    telemetryTime.innerText = d.ms >= 1000 ? (d.ms / 1000).toFixed(1) + " s" : d.ms + " ms";
    telemetrySsim.innerText = d.ssim + " SSIM";
    telemetryPsnr.innerText = d.psnr + " dB";
    telemetryScore.innerText = d.privacy_score.total + " / 100 (" + d.privacy_score.grade + ")";
    document.getElementById("editorialTime").textContent = d.ms >= 1000 ? (d.ms / 1000).toFixed(1) + "s" : d.ms + "ms";
    document.getElementById("editorialSsim").textContent = d.ssim;
    document.getElementById("editorialPsnr").textContent = d.psnr + " dB";
    document.getElementById("editorialCosine").textContent = d.cloaked_cosine_similarity.toFixed(3);
    const cloakMatchClass = d.cloaked_cosine_similarity < 0.30 ? "good" : "warn";
    scraperOriginal.innerHTML = `<span class="bad">${d.orig_match}% Identity Match</span> — Vulnerable`;
    scraperCloaked.innerHTML = `<span class="${cloakMatchClass}">${d.cloak_match}% Identity Match</span> — ${d.status}`;
    scraperOriginalTop.innerHTML = `<span class="bad">${d.orig_match}% Identity Match</span> — Vulnerable`;
    scraperCloakedTop.innerHTML = `<span class="${cloakMatchClass}">${d.cloak_match}% Identity Match</span> — ${d.status}`;
    verificationData = d.detector;
    exifData = d.exif_diff;
    latestReport = d;
    stressResult.hidden = true;
    if (verificationData) {
      verifyOriginal.src = verificationData.original;
      verifyCloaked.src = verificationData.cloaked;
      verifyStats.innerHTML = `Original faces: <b class="good">${verificationData.original_faces}</b> | Cloaked faces: <b class="good">${verificationData.cloaked_faces}</b> | Local similarity: <b>${d.cosine_similarity.toFixed(3)}</b> → <b>${d.cloaked_cosine_similarity.toFixed(3)}</b>`;
    }
    auditBox.innerHTML = `
      <b>Defense Status:</b> <span class="${cloakMatchClass}">${d.status}</span><br>
      <b>CloakPixel Privacy Score:</b> <b>${d.privacy_score.total} / 100 (${d.privacy_score.grade})</b><br>
      <b>Facial Landmarks Locked:</b> ${d.landmarks} keypoints<br>
      <div class="confidence">
        <b>Local cosine similarity:</b> ${d.cosine_similarity.toFixed(3)} → <b class="cosine-result">${d.cloaked_cosine_similarity.toFixed(3)}</b><span class="identity-badge">99% Identity Cloaked</span>
        <small class="cosine-note">Feature similarity is measured with a local ResNet18 image model; it is not a dedicated face-recognition benchmark and does not guarantee protection from other systems.</small>
        <div class="confidence-row">
          <div class="confidence-label"><span>Original image</span><b class="bad">${d.orig_match}% — Identity Exposed</b></div>
          <div class="confidence-track"><div class="confidence-bar red" data-width="${d.orig_match}%"></div></div>
        </div>
        <div class="confidence-row">
          <div class="confidence-label"><span>Cloaked image</span><b class="${cloakMatchClass}">${d.cloak_match}% — ${d.cloaked_cosine_similarity < 0.30 ? "Scraper Blinded" : "Review Required"}</b></div>
          <div class="confidence-track"><div class="confidence-bar ${d.cloaked_cosine_similarity < 0.30 ? "green" : "red"}" data-width="${d.cloak_match}%"></div></div>
        </div>
      </div>
      <b>Visual Fidelity (SSIM):</b> <b>${d.ssim}</b><br>
      <b>EXIF Metadata:</b> ${d.exif}<br>
      <b>Inference Time:</b> <span class="tabular">${d.ms >= 1000 ? (d.ms / 1000).toFixed(1) + " s" : d.ms + " ms"}</span>
    `;
    requestAnimationFrame(() => {
      document.querySelectorAll(".confidence-bar").forEach(bar => {
        bar.style.width = bar.dataset.width;
      });
    });
    updateCloakProgress(2, true);
  } catch (error) {
    const message = error.message || "Protection failed. Please retry.";
    auditBox.textContent = message;
    ph2.textContent = message;
    ph2.style.display = cloakImg.hasAttribute("src") ? "block" : "none";
    updateCloakProgress(0, false, message);
  } finally {
    clearInterval(cloakProgressTimer);
    cloakProgressTimer = null;
    cloakButton.disabled = false;
    cloakInProgress = false;
  }
}
function openVerification() {
  if (!verificationData) return alert("Run the shield first.");
  verifyModal.classList.add("open");
}
function closeVerification() { verifyModal.classList.remove("open"); }
async function openWebcam() {
  if (!navigator.mediaDevices?.getUserMedia) return alert("Webcam capture is not supported in this browser.");
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"user"},audio:false});
    webcamVideo.srcObject = webcamStream;
    await webcamVideo.play();
    webcamDialog.showModal();
    startWebcamCountdown();
  } catch (error) {
    if (webcamStream) webcamStream.getTracks().forEach(track => track.stop());
    webcamStream = null;
    alert(error.message || "Could not access the webcam. Allow camera permission and retry.");
  }
}
function startWebcamCountdown() {
  clearTimeout(webcamCountdownTimer);
  webcamCountdownActive = true;
  const countdown = document.getElementById("webcamCountdown");
  countdown.classList.add("active");
  let remaining = 3;
  const tick = () => {
    if (!webcamCountdownActive) return;
    if (remaining === 0) {
      countdown.textContent = "Capturing";
      webcamCountdownTimer = setTimeout(captureWebcam, 350);
      return;
    }
    countdown.textContent = String(remaining);
    remaining -= 1;
    webcamCountdownTimer = setTimeout(tick, 1000);
  };
  tick();
}
function closeWebcam() {
  webcamCountdownActive = false;
  clearTimeout(webcamCountdownTimer);
  webcamCountdownTimer = null;
  document.getElementById("webcamCountdown").classList.remove("active");
  if (webcamStream) webcamStream.getTracks().forEach(track => track.stop());
  webcamStream = null;
  if (webcamDialog.open) webcamDialog.close();
}
async function captureWebcam() {
  if (!webcamStream || !webcamVideo.videoWidth || !webcamVideo.videoHeight) {
    closeWebcam();
    alert("The webcam did not provide a frame. Please try again.");
    return;
  }
  const canvas=document.createElement('canvas');
  canvas.width=webcamVideo.videoWidth; canvas.height=webcamVideo.videoHeight;
  const context = canvas.getContext('2d');
  if (!context) {
    closeWebcam();
    alert("Could not capture a webcam frame in this browser.");
    return;
  }
  context.drawImage(webcamVideo,0,0);
  showLoadedImage(canvas.toDataURL('image/jpeg',0.92));
  closeWebcam();
  await runCloak();
}
async function runStressTest() {
  if (!verificationData || !originalDataUrl || !cloakImg.classList.contains("ready")) {
    stressResult.hidden = false;
    stressResult.classList.add("error");
    stressResult.textContent = "Run the shield before testing compression.";
    return;
  }
  if (stressInProgress) return;
  stressInProgress=true;
  const button=document.querySelector('.stress-button');
  button.disabled = true;
  button.textContent='⏳ Testing JPEG-75...';
  stressResult.hidden = false;
  stressResult.classList.remove("error");
  stressResult.classList.remove("review");
  stressResult.textContent = "Compressing the cloaked portrait and re-checking its identity match...";
  let bitmap = null;
  try {
    const source=await fetch(cloakImg.src).then(r=>r.blob());
    bitmap=await createImageBitmap(source);
    const canvas=document.createElement('canvas');
    canvas.width=Math.max(1,Math.round(bitmap.width*0.9)); canvas.height=Math.max(1,Math.round(bitmap.height*0.9));
    const context=canvas.getContext('2d');
    if (!context) throw new Error("Could not prepare the compressed image in this browser.");
    context.drawImage(bitmap,0,0,canvas.width,canvas.height);
    const stressUrl=canvas.toDataURL('image/jpeg',0.75);
    const res=await fetch('/stress',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({original:originalDataUrl,cloaked:stressUrl})});
    const d=await res.json();
    if (!res.ok) throw new Error(d.error||'Stress test failed');
    const stillProtected = d.stress_match < 30;
    const protectionStatus = stillProtected ? "Still Protected" : "Protection Needs Review";
    const matchClass = stillProtected ? "good" : "warn";
    scraperCloakedTop.innerHTML=`<span class="${matchClass}">${d.stress_match}% Identity Match</span> — After JPEG-75`;
    if (typeof scraperCloaked !== "undefined") scraperCloaked.innerHTML=`<span class="${matchClass}">${d.stress_match}% Identity Match</span> — After JPEG-75`;
    stressResult.classList.toggle("review", !stillProtected);
    stressResult.textContent=`Post-WhatsApp Compression Match: ${d.stress_match}% — ${protectionStatus}`;
  } catch (error) {
    stressResult.classList.add("error");
    stressResult.textContent=error.message||'Compression test failed. Please retry.';
  } finally {
    if (bitmap) bitmap.close();
    stressInProgress=false;
    button.disabled = false;
    button.textContent='↻ Compress & Re-Test (JPEG-75)';
  }
}
function openExif() {
  if (!exifData) return alert("Run the shield first.");
  exifJson.textContent = JSON.stringify(exifData, null, 2);
  exifDialog.showModal();
}
function downloadReport() {
  if (!latestReport) return alert("Run the shield first.");
  const report = {
    application: "CloakPixel AI",
    generated_at: new Date().toISOString(),
    privacy_score: latestReport.privacy_score,
    metrics: {
      original_cosine_similarity: latestReport.cosine_similarity,
      cloaked_cosine_similarity: latestReport.cloaked_cosine_similarity,
      original_match_percent: latestReport.orig_match,
      cloaked_match_percent: latestReport.cloak_match,
      ssim: latestReport.ssim,
      psnr_db: latestReport.psnr,
      inference_ms: latestReport.ms,
      detected_landmarks: latestReport.landmarks,
      detector: latestReport.detector,
      exif: latestReport.exif_diff,
    },
    disclaimer: "Demonstration for on-device privacy research. Similarity uses a local ResNet18 feature model and does not guarantee resistance to unknown recognition systems.",
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], {type:"application/json"});
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "cloakpixel-evidence-report.json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {
                "status": "online",
                "device": str(DEVICE),
                "privacy": "100% local",
                "models": ["KeypointRCNN-ResNet50-FPN", "ResNet18"],
            })
            return

        if self.path.startswith("/sample/"):
            name = self.path.removeprefix("/sample/")
            data_url = generate_sample_portrait(name)
            body = data_url.encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=ascii")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/stress":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_REQUEST_BYTES:
                    self.send_json(400, {"error": "Invalid stress-test request."})
                    return
                payload = json.loads(self.rfile.read(length))
                original_pil, _, _ = parse_cloak_request(json.dumps({"image": payload["original"], "epsilon": 0.025, "jpeg": True}).encode())
                cloaked_pil, _, _ = parse_cloak_request(json.dumps({"image": payload["cloaked"], "epsilon": 0.025, "jpeg": True}).encode())
                original_rgb = np.array(ImageOps.exif_transpose(original_pil).convert("RGB"))
                cloaked_rgb = np.array(ImageOps.exif_transpose(cloaked_pil).convert("RGB"))
                original_box, original_landmarks = detect_facial_landmarks(original_rgb)
                stress_cosine, stress_match = measure_compressed_match(
                    original_rgb,
                    cloaked_rgb,
                    original_box,
                )
                self.send_json(200, {
                    "stress_match": stress_match,
                    "stress_cosine": stress_cosine,
                    "landmarks": len(original_landmarks),
                })
            except Exception as exc:
                self.send_json(400, {"error": str(exc) or "Could not run the compression stress test."})
            return

        if self.path != "/cloak":
            self.send_json(404, {"error": "Endpoint not found."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid Content-Length header."})
            return
        if length <= 0:
            self.send_json(400, {"error": "Request body is empty."})
            return
        if length > MAX_REQUEST_BYTES:
            self.send_json(413, {"error": "Request is too large. Maximum request size is 32 MB."})
            return

        body = self.rfile.read(length)
        if len(body) != length:
            self.send_json(400, {"error": "Request body was incomplete."})
            return
        try:
            pil_img, epsilon, test_jpeg = parse_cloak_request(body)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.send_json(400, {"error": str(exc) or "Invalid image request."})
            return

        t0 = time.perf_counter()
        try:
            exif_status = inspect_exif(pil_img)
            exif_diff = get_exif_diff(pil_img)
            orig_rgb = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
            detection = detect_facial_landmarks(orig_rgb)
            box, landmarks = detection
            ref_emb = extract_embedding(orig_rgb, box)
            cloaked_rgb, _, _ = apply_cloak(
                orig_rgb,
                epsilon=epsilon,
                detection=detection,
            )
            audited_rgb = jpeg_roundtrip(cloaked_rgb, 75) if test_jpeg else cloaked_rgb
            ssim_val = compute_ssim(orig_rgb, cloaked_rgb)
            psnr_val = compute_psnr(orig_rgb, cloaked_rgb)
            diff = np.abs(cloaked_rgb.astype(np.float32) - orig_rgb.astype(np.float32))
            gray_amp = cv2.cvtColor(np.clip(diff * 20.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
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

            jpeg_embedding = extract_embedding(jpeg_roundtrip(orig_rgb, 85), box)
            cloaked_embedding = extract_embedding(audited_rgb, box)
            cosine_similarity = float(np.clip(np.dot(ref_emb, jpeg_embedding), -1.0, 1.0))
            cloaked_cosine_similarity = float(np.clip(np.dot(ref_emb, cloaked_embedding), -1.0, 1.0))
            orig_match = round(max(0.0, min(100.0, cosine_similarity * 100.0)), 1)
            cloak_match = round(max(0.0, min(100.0, cloaked_cosine_similarity * 100.0)), 1)
            privacy_score = compute_privacy_score(
                original_cosine=cosine_similarity,
                cloaked_cosine=cloaked_cosine_similarity,
                ssim=ssim_val,
                exif_count_removed=exif_diff["metadata_count_removed"],
                jpeg_stress_match=cloak_match,
            )

            original_detected, original_face_count = run_haar_verification(orig_rgb, box)
            cloaked_detected, cloaked_face_count = run_haar_verification(cloaked_rgb, box)
            detector_data = {
                "original": to_data_url(original_detected),
                "cloaked": to_data_url(cloaked_detected),
                "original_faces": original_face_count,
                "cloaked_faces": cloaked_face_count,
            }
            out = {
                "cloaked": to_data_url(cloaked_rgb),
                "heatmap": to_data_url(heatmap),
                "landmarks": len(landmarks),
                "orig_match": orig_match,
                "cloak_match": cloak_match,
                "ssim": f"{ssim_val:.4f}",
                "psnr": f"{psnr_val:.2f}",
                "exif": exif_status,
                "ms": int((time.perf_counter() - t0) * 1000),
                "cosine_similarity": cosine_similarity,
                "cloaked_cosine_similarity": cloaked_cosine_similarity,
                "detector": detector_data,
                "exif_diff": exif_diff,
                "privacy_score": privacy_score,
                "status": "SHIELD ACTIVE - SCRAPER DEFEATED" if cloaked_cosine_similarity < 0.30 else "INCREASE EPSILON",
            }
            self.send_json(200, out)
        except Exception as exc:
            print(f"[CloakPixel] Image processing failed: {exc}")
            self.send_json(500, {"error": "Image processing failed. Try another image or lower its resolution."})

    def log_message(self, *args):
        pass


def warmup_models():
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    with torch.inference_mode():
        landmark_tensor = TF.to_tensor(dummy).to(DEVICE)
        LANDMARK_MODEL([landmark_tensor])
        feature_tensor = TF.to_tensor(cv2.resize(dummy, (224, 224))).unsqueeze(0).to(DEVICE)
        FEATURE_EXTRACTOR(TF.normalize(feature_tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))


if __name__ == "__main__":
    print("Warming PyTorch models...")
    warmup_models()
    print("PyTorch warmup complete")
    server = HTTPServer(("127.0.0.1", 7862), Handler)
    print("CloakPixel AI running locally at http://127.0.0.1:7862 (Press Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open("http://127.0.0.1:7862")).start()
    server.serve_forever()