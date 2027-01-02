# CloakPixel AI

**An on-device adversarial privacy shield that measures, explains, and reduces unauthorized face-scraping risk before an image is shared.**

CloakPixel combines face landmark detection, expectation-over-transformation projected gradient descent, JPEG stress testing, metadata removal, and transparent reporting in one local demo.

## Pitch

Every published portrait can become a reusable biometric asset. CloakPixel gives people a measurable privacy tool: it detects a face locally, adds imperceptible adversarial noise around facial landmarks, evaluates feature similarity before and after JPEG compression, checks visual fidelity, and produces a downloadable evidence report.

No image or biometric embedding leaves the machine. The complete processing pipeline runs in PyTorch and OpenCV on the local device.

## Why CloakPixel Stands Out From Other Applications

- **Privacy-first architecture:** no cloud API, database, account, or image upload
- **Landmark-guided protection:** torchvision KeypointRCNN identifies facial regions
- **Robust 12-step EOT-PGD:** resize and noise transformations reduce simple replay or compression failures
- **Before/after comparison:** draggable split view, amplified perturbation map, and live metrics
- **Transparent CloakPixel Score:** 100-point composite for similarity reduction, fidelity, JPEG resilience, and metadata removal
- **JPEG-75 stress test:** re-tests the protected image after a realistic social-media-style compression
- **Local detector verification:** original and protected images are checked with OpenCV Haar face detection
- **Evidence export:** download a JSON report containing metrics, scores, detector output, and EXIF findings
- **Webcam and sample modes:** complete a live privacy demo with no external assets

## 90-Second Demo For You

1. Open a supplied portrait or capture one from the webcam.
2. Choose a perturbation budget.
3. Activate the shield.
4. Compare the original and protected portraits with the draggable split view.
5. Review similarity, SSIM, PSNR, landmark count, and privacy score.
6. Run the JPEG-75 re-test.
7. Open live detector verification and export the evidence report.

## Technical Pipeline

```text
Image input
  -> EXIF/metadata audit
  -> 320 px KeypointRCNN landmark inference
  -> Landmark-weighted face-region mask
  -> 12-step EOT-PGD optimization
  -> ResNet18 feature-similarity audit
  -> JPEG-75 stress test
  -> SSIM / PSNR / Haar verification
  -> 100-point privacy report
```

The optimization uses resize and noise variants to keep the perturbation effective across common transformations. The face-region perturbation is bounded by the selected epsilon budget.

## CloakPixel Score

| Component | Weight | Purpose |
|---|---:|---|
| Identity-disruption reduction | 50 | Measures decrease in local cosine similarity |
| Visual fidelity | 20 | Rewards high SSIM |
| JPEG resilience | 20 | Rewards robustness under compression |
| Metadata removal | 10 | Rewards removal of sensitive metadata tags |

The score is a demonstration metric, not a certification. Judges should inspect the underlying measurements rather than rely on the total alone.

## Honest Evaluation Limitations

- ResNet18 is a general image-feature surrogate, not a dedicated face-recognition benchmark.
- OpenCV Haar detection is a separate sanity check, not a measure of guaranteed anti-recognition.
- A low cosine score demonstrates resistance to this local surrogate only.
- No adversarial cloaking method can guarantee future protection against every recognition system.
- A high post-compression match is displayed as a warning to review or increase the perturbation budget.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:7862/`.

Optional health check:

```text
http://127.0.0.1:7862/health
```
