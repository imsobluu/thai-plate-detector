# Thai plate detector

[![CI](https://github.com/imsobluu/thai-plate-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/imsobluu/thai-plate-detector/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-imsobluu%2Fthai--plate--detector-yellow)](https://huggingface.co/imsobluu/thai-plate-detector)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](#quickstart)

The Thai plate detector is a single-class [YOLOv8n](https://github.com/ultralytics/ultralytics) model for license plate localization. Each detection consists of a bounding box and a confidence score for the class `plate` (ID 0). Character recognition requires a separate OCR model.

Six checkpoints were fine-tuned from COCO-pretrained `yolov8n.pt`. Two use [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) at input resolutions of 256 × 256 and 320 × 320. Four use [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) at 256 × 256, 320 × 320, 480 × 480 and 640 × 640.

Each checkpoint has two ONNX exports (opset 17), FP32 and statically quantized INT8. All 12 exports have 3,005,827 learned parameters after batch normalization fusion. The Python API and CLI use single-threaded ONNX Runtime on CPU and default to `plate-320-int8.onnx`.

[Model variants](#choose-a-model) · [Quickstart](#quickstart) · [Detection accuracy](#detection-accuracy) · [Shared timing & RT-DETR](docs/REFERENCE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Model card](docs/MODEL_CARD.md) · [Architecture](ARCHITECTURE.md)

<a id="choose-a-model"></a>
## Model variants and selection

![Overview of all twelve ONNX exports on public VRP test accuracy and model footprint](docs/overview.svg)

Every row below reports measured properties of the shipped ONNX file, generated from [`benchmarks/results/`](benchmarks/results/). Shared latency and peak RSS come from the single-pass 52-image CMU v1 validation container benchmark ([`benchmarks/results/reference.json`](benchmarks/results/reference.json), [`docs/REFERENCE.md`](docs/REFERENCE.md); `0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, JPEG decode through top-3 postprocessing). VRP test accuracy (`882` images, `902` plates) comes from [`benchmarks/results/external.json`](benchmarks/results/external.json) for CMU exports (zero-shot) and [`benchmarks/results/vrp-test.json`](benchmarks/results/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`benchmarks/results/reference.json`](benchmarks/results/reference.json) (matching [`benchmarks/results/accuracy.json`](benchmarks/results/accuracy.json) for CMU exports).

<!-- BEGIN GENERATED: unified-models-github -->
| Export | Family | Size (MiB) | Conv GFLOPs | CMU valid AP50 / AP50–95 | VRP test AP50 / AP50–95 | VRP P / R / F1 (`> 0.05`) | Shared CMU-52 mean / p95 (ms) | Shared CMU-52 Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`plate-320-int8`](models/plate-320-int8.onnx) *(default)* | CMU | 3.17 | 2.021 | 99.93% / 79.46% | 68.96% / 33.40% | 85.88% / 56.65% / 68.27% | 42.8 / 83.4 | 94.7 |
| [`plate-320-fp32`](models/plate-320-fp32.onnx) | CMU | 11.55 | 2.021 | 99.93% / 79.61% | 67.19% / 32.78% | 83.05% / 54.88% / 66.09% | 82.5 / 100.9 | 107.9 |
| [`plate-256-int8`](models/plate-256-int8.onnx) | CMU | 3.15 | 1.293 | 99.59% / 77.43% | 66.62% / 34.84% | 80.47% / 57.54% / 67.10% | 43.0 / 96.5 | 91.8 |
| [`plate-256-fp32`](models/plate-256-fp32.onnx) | CMU | 11.54 | 1.293 | 99.47% / 78.28% | 67.15% / 35.29% | 79.85% / 57.98% / 67.18% | 53.1 / 87.8 | 102.8 |
| [`vrp-256-int8`](models/vrp-256-int8.onnx) | VRP | 3.15 | 1.293 | 99.89% / 56.45% | 96.35% / 67.95% | 91.17% / 96.12% / 93.58% | 31.2 / 65.0 | 91.9 |
| [`vrp-256-fp32`](models/vrp-256-fp32.onnx) | VRP | 11.54 | 1.293 | 99.89% / 57.68% | 96.39% / 68.34% | 91.54% / 96.01% / 93.72% | 59.8 / 93.3 | 102.8 |
| [`vrp-320-int8`](models/vrp-320-int8.onnx) | VRP | 3.17 | 2.021 | 100.00% / 54.66% | 97.04% / 68.86% | 93.08% / 96.90% / 94.95% | 37.2 / 74.5 | 94.6 |
| [`vrp-320-fp32`](models/vrp-320-fp32.onnx) | VRP | 11.55 | 2.021 | 100.00% / 54.31% | 97.41% / 69.02% | 93.18% / 97.01% / 95.06% | 73.9 / 101.7 | 108.1 |
| [`vrp-480-int8`](models/vrp-480-int8.onnx) | VRP | 3.22 | 4.547 | 99.31% / 53.76% | 97.90% / 70.28% | 96.93% / 97.89% / 97.41% | 77.8 / 99.1 | 112.8 |
| [`vrp-480-fp32`](models/vrp-480-fp32.onnx) | VRP | 11.60 | 4.547 | 99.31% / 54.30% | 97.92% / 70.54% | 96.82% / 97.78% / 97.30% | 175.2 / 225.2 | 124.3 |
| [`vrp-640-int8`](models/vrp-640-int8.onnx) | VRP | 3.29 | 8.083 | 99.21% / 48.95% | 98.71% / 70.66% | 94.26% / 98.23% / 96.20% | 127.9 / 183.2 | 144.0 |
| [`vrp-640-fp32`](models/vrp-640-fp32.onnx) | VRP | 11.67 | 8.083 | 98.90% / 50.15% | 98.69% / 70.84% | 93.86% / 98.34% / 96.05% | 259.9 / 306.6 | 148.0 |
<!-- END GENERATED: unified-models-github -->

- **Parameters and nominal compute:** All 12 exports share **3,005,827 fused learned parameters** (`3,000,432` Conv weights and `5,395` Conv biases across `63` learned `Conv` nodes; excludes the fixed `16`-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Nominal batch-1 Conv-only compute (`1 MAC = 2 FLOPs`, decimal `1e9`): `0.647 GMAC` (`1.293 GFLOPs`) at `256`, `1.010 GMAC` (`2.021 GFLOPs`) at `320`, `2.273 GMAC` (`4.547 GFLOPs`) at `480`, and `4.041 GMAC` (`8.083 GFLOPs`) at `640` ([`benchmarks/results/complexity.json`](benchmarks/results/complexity.json), [`benchmarks/results/vrp-complexity.json`](benchmarks/results/vrp-complexity.json)).
- **Split provenance:** CMU validation (`52` images) is **in-domain** for the four CMU exports (and informed CMU checkpoint selection and cutoff analysis) and a **transfer evaluation** for the eight VRP exports and RT-DETRv2. VRP test (`882` images, `902` plates) is an **in-domain held-out test split** for the eight VRP exports (excluded from training and calibration) and a **zero-shot external evaluation** for the four CMU exports. Differences across families reflect training data size (`6,176` vs `141` images) and domain as well as input resolution.
- **Timing protocol separation:** Latency and RSS above use the single-pass `52`-image protocol in [`docs/REFERENCE.md`](docs/REFERENCE.md) (excluding ZIP read; with `52` samples, `p95` is sensitive to `0.5 vCPU` quota throttling). Historical two-pass container timings comparing the four CMU exports against Open Image Models YOLOv9-T (`118` pooled CMU samples including ZIP read) are kept separate in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Selection guide

| Operating constraint | Primary candidate | Summary evidence |
|---|---|---|
| Balanced accuracy, precision, and CPU latency on varied vehicles | `vrp-480-int8.onnx` | Highest VRP test F1 (`97.41%`, `28` FP), `97.90%` AP50, `70.28%` AP50–95, `53.50%` small-plate AP50–95; `77.8 ms` mean / `112.8 MiB` RSS on shared CMU-52 timing. |
| Maximum recall and small-plate localization | `vrp-640-int8.onnx` (or `fp32`) | Highest VRP AP50 (`98.71%` INT8 / `98.69%` FP32), recall (`98.23%` / `98.34%`), and small-plate AP50–95 (`54.88%` / `55.76%`); `127.9 ms` (`144.0 MiB` RSS) for INT8, `54–58` FP at `0.05`. |
| Tightest CPU latency on varied vehicles | `vrp-256-int8.onnx` or `vrp-320-int8.onnx` | `vrp-256-int8`: lowest mean latency (`31.2 ms`, `91.9 MiB` RSS, `96.35%` VRP AP50). `vrp-320-int8`: `37.2 ms` (`94.6 MiB` RSS), `97.04%` VRP AP50, `94.95%` F1. |
| CMU-domain framing, tight boxes, or default API compatibility | `plate-320-int8.onnx` *(default)* or `plate-256-int8.onnx` | `plate-320-int8`: `99.93%` AP50, `79.46%` AP50–95, `51/52` (`0` FP) on CMU valid; `42.8 ms` mean (`94.7 MiB` RSS); `0.031` natural FPPI. Both CMU exports score `< 3%` AP50–95 on VRP small plates. |
| Precision (`int8` vs `fp32`) | `int8` for CPU; `fp32` as reference | Static QDQ INT8 cuts size from `11.54–11.67 MiB` to `3.15–3.29 MiB` and reduces shared CMU-52 mean latency `1.2×–2.3×`, within `0.85` pp AP50–95 on CMU valid and `0.39` pp on VRP test. |

## Quickstart

Weights and code are hosted on [GitHub](https://github.com/imsobluu/thai-plate-detector) and mirrored on [Hugging Face](https://huggingface.co/imsobluu/thai-plate-detector) (which stores all six FP32 exports, `models/*-fp32.onnx`, via Git LFS/Xet because each exceeds `10 MiB`).

### Installation and CLI

Requires Python 3.12 with [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `onnxruntime==1.31.1`, `Pillow==13.0.0`):

```sh
git clone https://github.com/imsobluu/thai-plate-detector.git
cd thai-plate-detector
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest discover -s tests -t . -q

# Default CMU export (320 INT8)
python detect.py photo.jpg --size 320 --precision int8 --threshold 0.05

# VRP export (480 INT8)
python detect.py photo.jpg --family vrp --size 480 --precision int8 --threshold 0.05
```

| Flag | Default | Valid values |
|---|---|---|
| `--family` | `cmu` | `cmu`, `vrp` |
| `--size` | `320` | `256`, `320` for both families; `480`, `640` for `vrp` |
| `--precision` | `int8` | `int8`, `fp32` |
| `--threshold` | `0.05` | Float in `[0, 1]` (keeps detections with `score > threshold`) |

The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with oriented `width`, `height`, and up to three `plates`, each with `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels):

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

### Python API and single-file download

Reuse one `InferenceSession` across images and pass an already oriented `PIL.Image` (`detect()` does not apply EXIF transposition; `max_detections` defaults to `3` and accepts integers `1..100`):

```python
from PIL import Image, ImageOps
from detect import detect, session

runtime = session(size=480, precision="int8", family="vrp")  # default: session(320, "int8", family="cmu")
with Image.open("photo.jpg") as src:
    plates = detect(
        runtime,
        ImageOps.exif_transpose(src),
        threshold=0.05,
        max_detections=3,
    )
```

Download a single ONNX file from Hugging Face Hub without cloning the repository:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("imsobluu/thai-plate-detector", "models/vrp-480-int8.onnx")
```

The default `0.05` confidence cutoff is an exploratory operating point from the `52`-image CMU validation sweep and was not tuned per VRP resolution. Validate `--threshold` on target camera imagery, including plate-free frames, before deployment.

<a id="detection-accuracy"></a>
## Evaluation and benchmarks

All accuracy evaluations share one postprocessing pipeline (`NMS` at IoU `0.45` for YOLOv8n; no NMS for the RT-DETRv2 reference):

- **Fixed-cutoff metrics (Precision, Recall, F1):** CLI operating point (`score > 0.05`, top `3` detections per image, greedy one-to-one matching at IoU `≥ 0.50`). Exact two-sided 95% Clopper-Pearson binomial confidence intervals are reported for recall; multi-plate scenes and retained near-duplicates can make binomial intervals narrower than true sampling uncertainty.
- **COCO box metrics (`mAP@50`, `mAP@75`, `mAP@50–95`, `AR@100`):** Single-class (`plate`) COCO evaluation ranking up to `100` boxes per image with `score > 0` (except the historical six-model YOLOv9-T comparison in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), which uses `score > 0.001` to match the YOLOv9-T baseline score floor). Because ranked COCO AP includes scores `≤ 0.05`, `mAP@50` can exceed fixed-cutoff recall.

### RT-DETRv2 comparison on VRP test

On 882 images with 902 labeled plates, RT-DETRv2 and VRP 640 INT8 each missed 17 plates at a score cutoff of 0.20. They missed different plates. VRP 480 INT8 recorded two fewer false positives than RT-DETRv2 and six more misses.

<!-- BEGIN GENERATED: vrp-reference -->
| Detector | AP50 | AP50–95 | F1 (>0.20) | Mean (ms) | p95 (ms) | Peak RSS (MiB) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| RT-DETRv2 FP32 | 98.56% | 71.10% | 97.95% | 4,832.5 | 8,155.9 | 447.8 | 1.0× |
| `vrp-256-int8` | 96.35% | 67.95% | 96.21% | 40.3 | 90.6 | 96.7 | 120.1× |
| `vrp-320-int8` | 97.04% | 68.86% | 97.16% | 36.0 | 74.5 | 99.6 | 134.3× |
| `vrp-480-int8` | 97.90% | 70.28% | 97.72% | 94.2 | 169.5 | 118.8 | 51.3× |
| `vrp-640-int8` | 98.71% | 70.66% | 97.68% | 177.1 | 328.5 | 147.8 | 27.3× |
<!-- END GENERATED: vrp-reference -->

Each worker had 0.5 vCPU and 512 MiB with no swap. Six RT-DETRv2 workers split the images. One worker per YOLOv8n model processed the full split. Speedup compares mean time per image, including JPEG decoding and postprocessing. Concurrent workers shared a host, so contention can affect the timing order. AP uses up to 100 ranked detections. F1 uses the top three at IoU ≥ 0.50.

[Detection counts at 0.05 and 0.20 and reproduction instructions](docs/BENCHMARKS.md#rt-detrv2-comparison-on-vrp-test) · [Full results](benchmarks/results/vrp-reference.json)

![VRP precision-recall curves across all eight VRP exports](docs/vrp-pr.svg)

<a id="vrp-models"></a><a id="cmu-models"></a><a id="measured-performance"></a>
### Key findings and detailed reports

- **VRP family (in-domain test, `882` images / `902` plates):** Across the eight VRP exports, `mAP@50` ranges from `96.35%` to `98.71%`, `mAP@50–95` from `67.95%` to `70.84%`, and small-plate `AP50–95` (`151` plates) from `47.84%` to `55.76%` ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#external-test-on-vehicle-registration-plates), [`benchmarks/results/vrp-test.json`](benchmarks/results/vrp-test.json), [`benchmarks/results/vrp-curves.json`](benchmarks/results/vrp-curves.json)).
- **CMU family (in-domain `52` valid / `7` test; external zero-shot):** In-domain CMU validation reaches `99.47%–99.93%` `mAP@50` and `77.43%–79.61%` `mAP@50–95` (`50–51/52` at `> 0.05`; `7/7` on test, 95% CI `59.04%–100.00%`). Zero-shot on VRP drops to `66.62%–68.96%` `mAP@50` and `1.82%–2.68%` small-plate `AP50–95`; on AU Parking v4 (`816` images, `840` labels, `657` full-frame boxes), full-split `mAP@50` is `11.42%–11.59%` (`0/709` on `half_or_more`, `67.94%–69.47%` recall on exploratory `under_half`). Full tables, threshold sweeps, overlap audit (`7/7` CMU test stems match AU test at `IoU ≥ 0.999`), and negative-scene FPPI (`0.010–0.031` natural FPPI for CMU vs `0.557–0.567` for YOLOv9-T) are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
- **Shared CMU-52 timing vs. RT-DETRv2 FP32:** On identical `0.5 vCPU` / `512 MiB` containers, external `RT-DETRv2 FP32` (`640`) reached `100.00%` AP50 and `66.05%` AP50–95 at `4,157.2 ms` mean and `440.5 MiB` peak RSS—`32×–133×` slower than the INT8 YOLOv8n exports (`31.2–127.9 ms`, `91.8–144.0 MiB` RSS). Full 13-row table, digests, and reproduction steps are in [`docs/REFERENCE.md`](docs/REFERENCE.md).
- **Historical YOLOv9-T baselines:** Two-pass CMU timing (`118` samples) and VRP transfer comparisons against [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T (`256`, `384`) are preserved in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`benchmarks/historical/`](benchmarks/historical/).

## Intended uses, limitations, and privacy

- **Intended use:** Local, CPU-only bounding-box localization of license plates in full-vehicle photographs for downstream OCR or redaction pipelines.
- **Out-of-scope uses:** Character recognition (OCR), unattended enforcement, ticketing, tolling, access control, surveillance tracking, safety-critical automotive control, or consequential automated decisions without domain validation and human oversight.
- **Observed limitations and failure modes:**
  - *Pre-cropped or full-frame plates:* On AU Parking v4 `half_or_more` (`708` images, `709` plates, `657` full-frame boxes), all four CMU exports recorded `0/709` recall (`0.00%`, 95% CI `0.00%–0.52%`) and `38–55` false positives. The detectors require vehicle/scene context around the plate.
  - *Small plates and domain shift (CMU family):* CMU v1 contains `0` COCO-small plates and `141` training images; zero-shot CMU recall drops to `54.88%–57.98%` on VRP (`< 3%` small-plate AP50–95).
  - *Dataset coverage and unmeasured VRP negatives:* Country distribution in VRP v1 is unverified, VRP test contains `0` plate-free scenes, and negative-scene FPPI has not been measured for the eight VRP exports.
  - *Cross-dataset overlap:* All `7` CMU test stems appear in AU Parking v4 test (`IoU ≥ 0.999`); do not pool CMU and AU test sets. Within CMU v1, `10` validation and `2` test photos share 14-digit timestamp prefixes with training photos ([`benchmarks/results/audit.json`](benchmarks/results/audit.json)).
  - *Calibration and threshold sensitivity:* The `0.05` default came from `52` plate-positive CMU validation images; confidence calibration differs across families and architectures. CMU INT8 calibration used `141` square `640 × 640` images without padding, whereas VRP INT8 calibration used `160` letterboxed training images.
  - *Output cap and EXIF boundary:* CLI caps outputs at `3` boxes (`max_detections` `1..100` in Python) and applies `ImageOps.exif_transpose`; Python callers must pass pre-oriented images.
- **Privacy and ethics:** Vehicle images and license plates can identify individuals and may be regulated as personal data (e.g., Thailand's PDPA, GDPR). Inference runs locally without uploading images; operators remain responsible for lawful collection, data minimization, access control, and human oversight.

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for the Hugging Face model card and structured `model-index` metadata.

## Reproducibility, training, and verification

### Evaluation and verification commands

Keep external dataset archives outside the checkout. Accuracy evaluators require `pycocotools==2.0.11` (kept out of `requirements.txt`):

```sh
# 1. Verify checksums, unit tests, static complexity, and documentation sync
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest discover -s tests -t . -q
python training/complexity.py --check benchmarks/results/complexity.json
python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json
python scripts/generate_docs.py --check
python scripts/validate_docs.py --check-checksums

# 2. Run evaluators via the unified evaluation CLI (see `python -m evaluation --help`)
python -m pip install pycocotools==2.0.11
python -m evaluation benchmark /path/to/cmu.zip --size 320 --precision int8 --split valid
python -m evaluation accuracy /path/to/cmu.zip
python -m evaluation vrp-eval /path/to/vrp-test.zip
python -m evaluation vrp-curves /path/to/vrp-test.zip --output runs/vrp-curves.json
```

Keep test splits strictly out of training, INT8 calibration, and threshold tuning. Container timing, external audits, and plot regeneration are documented in [`docs/REFERENCE.md`](docs/REFERENCE.md) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Training and quantization

Training uses a separate CUDA environment ([`training/requirements.txt`](training/requirements.txt): PyTorch `2.14.1`, inference deps, Ultralytics `8.4.165`, PyYAML, ONNX `1.23.2`) and COCO-pretrained [`yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) (SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`):

- **CMU family ([`training/train.py`](training/train.py)):** Trains `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, `seed=17`, `amp=False`, no flips/mosaic; logs in [`training/320.csv`](training/320.csv), [`training/256.csv`](training/256.csv)), exports opset-17 FP32 ONNX, and calibrates static MinMax QDQ INT8 (`63/64` `Conv` nodes quantized, `/model.22/dfl/conv/Conv` FP32) on `141` training images.
- **VRP family ([`training/train_vrp.py`](training/train_vrp.py), [`training/quantize_vrp.py`](training/quantize_vrp.py)):** Prepares deduplicated splits (`1,765` valid, `6,176` train; `test` excluded), trains `15` epochs at `256`/`320`/`480`/`640` (`AdamW`, `lr0=0.001`, batch `64`, `seed=17`, mixed precision, no flips/mosaic; logs in `training/vrp-*.csv`), exports FP32 ONNX, and calibrates CPU static MinMax QDQ INT8 on `160` letterboxed training images (`seed=17`).

```sh
# CMU rebuild (writes to runs/320 and runs/256, exist_ok=False)
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256

# VRP rebuild and CPU quantization/staging
python training/train_vrp.py prepare --zips-dir /path/to/vrp-archives --work-dir runs/vrp
python training/train_vrp.py train --work-dir runs/vrp --base /path/to/yolov8n.pt --sizes 256 320 480 640
python training/quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS
```

Provenance and byte-level packaging records are stored in [`benchmarks/results/environment.json`](benchmarks/results/environment.json), [`benchmarks/results/packaging.json`](benchmarks/results/packaging.json), and [`benchmarks/results/vrp-packaging.json`](benchmarks/results/vrp-packaging.json) (original GPU model, CUDA driver, and full lockfile were not recorded; reproduced weights can vary across hardware/library versions).

## License, attribution, and citation

- **Code and weights:** [GNU AGPL v3](LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) via fine-tuning, ONNX export, and quantization; see [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training and in-domain evaluation datasets:**
  - **CMU family:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (polygon labels converted to enclosing rectangles; source imagery excluded).
  - **VRP family:** Augmented Startups, [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [`keremberke/license-plate-object-detection` (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data).
- **External zero-shot evaluation datasets and baselines:**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - [Ultralytics COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) (`97` selected negative control scenes without visible plates).
  - External benchmark references: [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) and [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (weights excluded from this repository).

### Citation

```bibtex
@misc{imsobluu2026thaiplatedetector,
  author       = {imsobluu},
  title        = {Thai Plate Detector: Lightweight YOLOv8n ONNX Models for CPU License Plate Detection},
  year         = {2026},
  howpublished = {\url{https://github.com/imsobluu/thai-plate-detector}},
  note         = {ONNX weights mirrored at \url{https://huggingface.co/imsobluu/thai-plate-detector}}
}
```

When citing derived work, also credit Ultralytics YOLOv8 and the relevant CC BY 4.0 dataset authors.

## Working with an agent

Point coding agents to [`AGENTS.md`](AGENTS.md) (imported by [`CLAUDE.md`](CLAUDE.md)) and [`ARCHITECTURE.md`](ARCHITECTURE.md). Never hand-edit generated benchmark tables or Hugging Face `model-index` entries—regenerate them with `python scripts/generate_docs.py` and verify with `python scripts/generate_docs.py --check` and `python scripts/validate_docs.py --check-checksums`.

---

[Model card](docs/MODEL_CARD.md) · [Shared timing & RT-DETR](docs/REFERENCE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md)
