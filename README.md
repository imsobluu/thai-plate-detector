# Thai plate detector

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

### Unified comparison of all 12 exports

Every row reports measured properties of the shipped ONNX file. Shared latency and peak RSS come exclusively from the 52-image CMU v1 validation container benchmark ([`benchmarks/reference.json`](benchmarks/reference.json), [`docs/REFERENCE.md`](docs/REFERENCE.md)), run under identical limits (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, one serial pass from JPEG decode through top-3 postprocessing). VRP test accuracy (`882` images, `902` plates) comes from [`benchmarks/external.json`](benchmarks/external.json) for CMU exports (zero-shot) and [`benchmarks/vrp-test.json`](benchmarks/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`benchmarks/reference.json`](benchmarks/reference.json) (matching [`benchmarks/accuracy.json`](benchmarks/accuracy.json) for CMU exports).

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

- **Parameters and nominal compute:** All twelve exports contain **3,005,827 fused learned parameters** (`3,000,432` Conv weights and `5,395` Conv biases across 63 learned `Conv` nodes; excludes the fixed 16-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Nominal Conv-only compute at batch 1 (`1 MAC = 2 FLOPs`, decimal `1e9` scaling): `256` uses `0.647 GMAC` (`1.293 GFLOPs`), `320` uses `1.010 GMAC` (`2.021 GFLOPs`), `480` uses `2.273 GMAC` (`4.547 GFLOPs`), and `640` uses `4.041 GMAC` (`8.083 GFLOPs`). INT8 quantization reduces file size by ~3.6× and changes arithmetic precision without changing nominal Conv op counts. Static graph analyses are recorded in [`benchmarks/complexity.json`](benchmarks/complexity.json) (CMU) and [`benchmarks/vrp-complexity.json`](benchmarks/vrp-complexity.json) (VRP).
- **Training-split overlap by family:** CMU validation (`52` images) is **in-domain** for the four CMU exports (and informed CMU checkpoint selection and threshold analysis) and a **transfer evaluation** for the eight VRP exports and RT-DETRv2. Conversely, VRP test (`882` images, `902` plates) is an **in-domain held-out test split** for the eight VRP exports (excluded from VRP training and calibration) and a **zero-shot external evaluation** for the four CMU exports. Accuracy differences across families reflect dataset domain and training size (`6,176` vs `141` images) as well as resolution.
- **Shared timing protocol vs. separate two-pass baseline timing:** The latency and RSS columns above reflect the single-pass 52-image CMU validation protocol in [`docs/REFERENCE.md`](docs/REFERENCE.md) (JPEG decode through postprocessing; with 52 samples per model, p95 is sensitive to CPU quota throttling). Separate two-pass container timings comparing the four CMU exports against the Open Image Models YOLOv9-T baselines (`118` pooled CMU samples, including ZIP read) are reported separately under [Measured performance](#measured-performance) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Selection summary by operating constraint

| Deployment constraint | Primary candidate | Measured evidence |
|---|---|---|
| Balanced accuracy, precision, and CPU latency on varied vehicle imagery | `vrp-480-int8.onnx` | Highest VRP test F1 (`97.41%`; `96.93%` precision, `97.89%` recall, `28` FP—lowest false-positive count among VRP exports at `> 0.05`), `97.90%` AP50, `70.28%` AP50–95, `53.50%` small-plate AP50–95; `99.31%` AP50 and `100.00%` recall (`52/52`) on CMU validation transfer; `3.22 MiB`, `4.547` Conv GFLOPs, `77.8 ms` mean / `99.1 ms` p95, `112.8 MiB` RSS on shared CMU-52 timing. |
| Maximum recall and small-plate localization with higher CPU and memory budget | `vrp-640-int8.onnx` (or `vrp-640-fp32.onnx`) | Highest VRP AP50 (`98.71%` INT8 / `98.69%` FP32), AP50–95 (`70.66%` / `70.84%`), recall (`98.23%` / `98.34%`, `886–887/902`), and small-plate AP50–95 (`54.88%` / `55.76%`), at `8.083` Conv GFLOPs and `127.9 ms` (`144.0 MiB` RSS) for INT8 or `259.9 ms` (`148.0 MiB` RSS) for FP32 on shared CMU-52 timing; emits `54–58` FP on VRP test at `0.05`. |
| Strictest CPU latency budget on broader vehicle imagery | `vrp-256-int8.onnx` or `vrp-320-int8.onnx` | `vrp-256-int8`: lowest shared CMU-52 mean latency (`31.2 ms` mean / `65.0 ms` p95, `91.9 MiB` RSS, `1.293` GFLOPs) with `96.35%` VRP AP50, `67.95%` AP50–95, and `93.58%` F1 (`84` FP). `vrp-320-int8`: `37.2 ms` mean / `74.5 ms` p95 (`94.6 MiB` RSS, `2.021` GFLOPs), `97.04%` VRP AP50, `68.86%` AP50–95, `94.95%` F1 (`65` FP), and `100.00%` CMU validation AP50. |
| CMU-domain Thai vehicle framing, tight bounding boxes, or default API compatibility | `plate-320-int8.onnx` *(default)* or `plate-256-int8.onnx` | `plate-320-int8`: `99.93%` AP50, `79.46%` AP50–95, `51/52` matches (`0` FP) on CMU validation; `42.8 ms` mean / `83.4 ms` p95 (`94.7 MiB` RSS) on shared CMU-52 timing; `0.031` natural background FPPI (`3/97`). `plate-256-int8`: `3.15 MiB`, `1.293` GFLOPs, `99.59%` AP50, `77.43%` AP50–95, `51/52` (`2` FP) on CMU validation. Both CMU exports score `< 3%` AP50–95 on VRP small plates. |
| Precision choice (`int8` vs `fp32`) | `int8` for CPU deployment; `fp32` as unquantized reference | Static QDQ INT8 reduces model size from `11.54–11.67 MiB` to `3.15–3.29 MiB` and reduces shared CMU-52 mean latency by `1.2×–2.3×` across all six checkpoints, while remaining within `0.85` pp AP50–95 on CMU validation and `0.39` pp AP50–95 on VRP test. |
| External baselines (`RT-DETRv2`, `YOLOv9-T`) | Evaluated in [`docs/REFERENCE.md`](docs/REFERENCE.md) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | On shared CMU-52 timing, `RT-DETRv2 FP32` (`640`) reached `100.00%` AP50 and `66.05%` AP50–95 (`52/52` recall, `10` FP) at `4,157.2 ms` mean and `440.5 MiB` peak RSS (`32×–133×` slower than the INT8 YOLOv8n exports). Against Open Image Models `YOLOv9-T 384`, CMU exports had lower CMU latency (`44.3` vs `153.6 ms` two-pass) and lower natural background FPPI (`0.031` vs `0.567`), whereas on VRP test `YOLOv9-T 384` (`96.24%` AP50, `56.40%` AP50–95) outperformed zero-shot CMU exports and scored below all eight in-domain VRP exports (`96.35%–98.71%` AP50, `67.95%–70.84%` AP50–95); baseline training overlap is unknown. |

## Quickstart

Weights and code are hosted on [GitHub](https://github.com/imsobluu/thai-plate-detector) and mirrored on [Hugging Face](https://huggingface.co/imsobluu/thai-plate-detector). Hugging Face stores all six FP32 exports (`models/*-fp32.onnx`, each `> 10 MiB`) via Git LFS/Xet.

### Installation and CLI usage

Requires Python 3.12 with [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `onnxruntime==1.31.1`, `Pillow==13.0.0`):

```sh
git clone https://github.com/imsobluu/thai-plate-detector.git
cd thai-plate-detector
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q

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

The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON containing oriented `width`, `height`, and up to three `plates`, each with `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels):

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

### Python API and single-file download

In Python, reuse a single `InferenceSession` across images and pass an already oriented `PIL.Image` (`detect()` does not apply EXIF transposition; `max_detections` defaults to `3` and accepts integers `1..100`):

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

To fetch a single ONNX artifact from Hugging Face Hub without cloning the full repository:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("imsobluu/thai-plate-detector", "models/vrp-480-int8.onnx")
```

The default `0.05` score threshold is an exploratory operating point derived from the 52-image CMU validation sweep and was not independently tuned per VRP resolution. Validate `--threshold` against target camera imagery, including plate-free frames, before deployment.

## Detection accuracy

All accuracy evaluations below share the same postprocessing pipeline (`NMS` at IoU `0.45` for all YOLOv8n exports; no NMS for the RT-DETRv2 reference):

- **Fixed-cutoff metrics (Precision, Recall, F1):** CLI operating point (`score > 0.05`, top `3` detections per image, greedy one-to-one matching at IoU `≥ 0.50`).
- **COCO box metrics (`mAP@50`, `mAP@75`, `mAP@50–95`, `AR@100`):** Single-class (`plate`) COCO evaluation ranking up to `100` boxes per image with `score > 0` (except the six-model YOLOv9-T comparison in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), which uses `score > 0.001` to match the YOLOv9-T baseline score floor). Because ranked COCO AP includes detections below `0.05`, `mAP@50` can exceed fixed-cutoff recall.

### Shared CMU validation and RT-DETR comparison

All twelve YOLOv8n exports and one portable FP32 ORT conversion of [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) (`640 × 640` input) were evaluated under the same container protocol on the `52` CMU v1 validation images (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, one serial pass). For the CMU family this split is in-domain; for the VRP family and RT-DETRv2 it is a transfer evaluation. Full protocol, artifact digests, and reproduction commands are in [`docs/REFERENCE.md`](docs/REFERENCE.md) and [`benchmarks/reference.json`](benchmarks/reference.json).

![Mean and p95 latency across all twelve YOLOv8n exports and RT-DETRv2 FP32 on CMU validation](docs/reference.svg)

| Model | Input | Split status | Precision | Recall (TP/52) | AP50 | AP50–95 | Mean (ms) | p95 (ms) | Peak RSS (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETRv2 FP32` *(external)* | 640 | Transfer | 83.87% | 100.00% (52/52) | 100.00% | 66.05% | 4157.2 | 5686.1 | 440.5 |
| `plate-320-int8` *(default)* | 320 | In-domain | 100.00% | 98.08% (51/52) | 99.93% | 79.46% | 42.8 | 83.4 | 94.7 |
| `plate-320-fp32` | 320 | In-domain | 100.00% | 96.15% (50/52) | 99.93% | 79.61% | 82.5 | 100.9 | 107.9 |
| `plate-256-int8` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.59% | 77.43% | 43.0 | 96.5 | 91.8 |
| `plate-256-fp32` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.47% | 78.28% | 53.1 | 87.8 | 102.8 |
| `vrp-256-int8` | 256 | Transfer | 81.25% | 100.00% (52/52) | 99.89% | 56.45% | 31.2 | 65.0 | 91.9 |
| `vrp-256-fp32` | 256 | Transfer | 82.54% | 100.00% (52/52) | 99.89% | 57.68% | 59.8 | 93.3 | 102.8 |
| `vrp-320-int8` | 320 | Transfer | 74.29% | 100.00% (52/52) | 100.00% | 54.66% | 37.2 | 74.5 | 94.6 |
| `vrp-320-fp32` | 320 | Transfer | 77.61% | 100.00% (52/52) | 100.00% | 54.31% | 73.9 | 101.7 | 108.1 |
| `vrp-480-int8` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 53.76% | 77.8 | 99.1 | 112.8 |
| `vrp-480-fp32` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 54.30% | 175.2 | 225.2 | 124.3 |
| `vrp-640-int8` | 640 | Transfer | 74.29% | 100.00% (52/52) | 99.21% | 48.95% | 127.9 | 183.2 | 144.0 |
| `vrp-640-fp32` | 640 | Transfer | 72.22% | 100.00% (52/52) | 98.90% | 50.15% | 259.9 | 306.6 | 148.0 |

All eight VRP exports and RT-DETRv2 matched `52/52` plates (`100.00%` recall, 95% CI `93.15%–100.00%`) at `score > 0.05` on CMU validation, with lower precision (`72.22%–83.87%`, `10–20` extra boxes) and looser IoU alignment (`AP50–95` `48.95%–66.05%`) than the in-domain CMU exports (`77.43%–79.61%`).

<a id="vrp-models"></a>
### VRP models

The eight VRP exports (`vrp-{256,320,480,640}-{int8,fp32}.onnx`) were derived from four YOLOv8n checkpoints fine-tuned independently per resolution on `6,176` deduplicated training images from [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via the pinned COCO archives at [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data)) for 15 epochs on a Colab T4 GPU. Checkpoints were selected on `1,765` validation images, and static INT8 QDQ quantization was calibrated on `160` letterboxed training images (`seed=17`). Country distribution in VRP v1 is unverified.

#### VRP test accuracy

Measured directly on the shipped ONNX files over the held-out VRP test split (`test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, **882 images, 902 labeled plates, 0 empty scenes**). Source report: [`benchmarks/vrp-test.json`](benchmarks/vrp-test.json).

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`vrp-256-int8`](models/vrp-256-int8.onnx) | 96.35% | 81.31% | 67.95% | 71.86% | 91.17% | 96.12% (867/902) | 94.64%–97.28% | 84 | 93.58% |
| [`vrp-256-fp32`](models/vrp-256-fp32.onnx) | 96.39% | 82.62% | 68.34% | 72.18% | 91.54% | 96.01% (866/902) | 94.52%–97.19% | 80 | 93.72% |
| [`vrp-320-int8`](models/vrp-320-int8.onnx) | 97.04% | 80.97% | 68.86% | 72.69% | 93.08% | 96.90% (874/902) | 95.54%–97.93% | 65 | 94.95% |
| [`vrp-320-fp32`](models/vrp-320-fp32.onnx) | 97.41% | 81.85% | 69.02% | 72.73% | 93.18% | 97.01% (875/902) | 95.67%–98.02% | 64 | 95.06% |
| [`vrp-480-int8`](models/vrp-480-int8.onnx) | 97.90% | 85.82% | 70.28% | 73.94% | 96.93% | 97.89% (883/902) | 96.73%–98.73% | 28 | 97.41% |
| [`vrp-480-fp32`](models/vrp-480-fp32.onnx) | 97.92% | 85.78% | 70.54% | 74.29% | 96.82% | 97.78% (882/902) | 96.60%–98.64% | 29 | 97.30% |
| [`vrp-640-int8`](models/vrp-640-int8.onnx) | 98.71% | 85.13% | 70.66% | 74.66% | 94.26% | 98.23% (886/902) | 97.14%–98.98% | 54 | 96.20% |
| [`vrp-640-fp32`](models/vrp-640-fp32.onnx) | 98.69% | 85.92% | 70.84% | 74.76% | 93.86% | 98.34% (887/902) | 97.27%–99.07% | 58 | 96.05% |

Exact two-sided 95% Clopper-Pearson binomial intervals assume independent trials; multi-plate images and retained near-duplicate scenes (`14` earlier-match images at `32 × 32` correlation `≥ 0.95` in [`benchmarks/audit.json`](benchmarks/audit.json)) can make these intervals narrower than true sampling uncertainty. Precision–recall curves and descriptive threshold sweeps across all eight VRP exports are recorded in [`benchmarks/vrp-curves.json`](benchmarks/vrp-curves.json) (generated by [`vrp_curves.py`](vrp_curves.py)).

![VRP precision-recall curves across all eight VRP exports](docs/vrp-pr.svg)

<a id="cmu-models"></a>
### In-domain: CMU Thailand License Plates v1

Each CMU v1 validation (`N = 52`) and test (`N = 7`) image is a `640 × 640` square containing one labeled plate and no empty scenes. Exact 95% Clopper-Pearson binomial intervals are reported alongside point recall; `7/7` on the test split corresponds to a 95% CI of `59.04%–100.00%`. Source report: [`benchmarks/accuracy.json`](benchmarks/accuracy.json).

| Split | Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/N) | Recall 95% CI | FP | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (`N = 52`) | `plate-320-int8` | 99.93% | 92.89% | 79.46% | 82.31% | 100.00% | 98.08% (51/52) | 89.74%–99.95% | 0 | 99.03% |
| Validation (`N = 52`) | `plate-320-fp32` | 99.93% | 95.47% | 79.61% | 82.88% | 100.00% | 96.15% (50/52) | 86.79%–99.53% | 0 | 98.04% |
| Validation (`N = 52`) | `plate-256-int8` | 99.59% | 97.38% | 77.43% | 82.12% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Validation (`N = 52`) | `plate-256-fp32` | 99.47% | 97.27% | 78.28% | 82.69% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Test (`N = 7`) | `plate-320-int8` | 100.00% | 100.00% | 75.95% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-320-fp32` | 100.00% | 100.00% | 78.10% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-256-int8` | 100.00% | 100.00% | 80.00% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-256-fp32` | 100.00% | 100.00% | 79.03% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |

macOS and Linux ARM64 (`0.5 vCPU`, `512 MiB`) runs of [`accuracy.py`](accuracy.py) produced identical scores.

#### Threshold sweep and uncertainty

The default `0.05` cutoff was selected empirically from the CMU v1 validation sweep in [`benchmarks/results.json`](benchmarks/results.json) (recorded for `plate-320-int8` and `plate-256-int8`; FP32 threshold sweeps were not recorded in that report):

- True-positive plate detections occur down to raw scores below `0.20`: raising the cutoff from `0.05` to `0.20` lowers `plate-320-int8` matches from `51/52` (`98.08%`, 95% CI `89.74%–99.95%`) to `46/52` (`88.46%`, 95% CI `76.56%–95.65%`) with `0` extra boxes, and lowers `plate-256-int8` from `51/52` to `47/52` (`90.38%`, 95% CI `78.97%–96.80%`).
- For `plate-320-int8`, `0.04` and `0.05` form a validation plateau at `51/52` matched plates with `0` extra boxes (`99.03%` F1). Lowering the cutoff to `0.03` adds `2` extra boxes without recovering the 52nd plate; `0.025–0.02` recovers `52/52` with `3` extra boxes, and `0.01` emits `22` extra boxes.
- `plate-320-fp32` matches `50/52` plates at `score > 0.05` (`96.15%`, 95% CI `86.79%–99.53%`) while retaining `99.93%` `mAP@50`, confirming that its two missed plates remain ranked above background with scores `≤ 0.05`.

<details>
<summary>View all ten CMU validation score thresholds and exact 95% recall intervals</summary>

| Threshold (`score >`) | 320 INT8 TP/52 | 320 INT8 FP | 320 INT8 P | 320 INT8 R (95% CI) | 320 INT8 F1 | 256 INT8 TP/52 | 256 INT8 FP | 256 INT8 P | 256 INT8 R (95% CI) | 256 INT8 F1 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|
| 0.200 | 46/52 | 0 | 100.00% | 88.46% (76.56–95.65%) | 93.88% | 47/52 | 0 | 100.00% | 90.38% (78.97–96.80%) | 94.95% |
| 0.150 | 47/52 | 0 | 100.00% | 90.38% (78.97–96.80%) | 94.95% | 48/52 | 0 | 100.00% | 92.31% (81.46–97.86%) | 96.00% |
| 0.100 | 49/52 | 0 | 100.00% | 94.23% (84.05–98.79%) | 97.03% | 50/52 | 1 | 98.04% | 96.15% (86.79–99.53%) | 97.09% |
| 0.075 | 50/52 | 0 | 100.00% | 96.15% (86.79–99.53%) | 98.04% | 51/52 | 1 | 98.08% | 98.08% (89.74–99.95%) | 98.08% |
| **0.050** *(default)* | **51/52** | **0** | **100.00%** | **98.08% (89.74–99.95%)** | **99.03%** | **51/52** | **2** | **96.23%** | **98.08% (89.74–99.95%)** | **97.14%** |
| 0.040 | 51/52 | 0 | 100.00% | 98.08% (89.74–99.95%) | 99.03% | 51/52 | 2 | 96.23% | 98.08% (89.74–99.95%) | 97.14% |
| 0.030 | 51/52 | 2 | 96.23% | 98.08% (89.74–99.95%) | 97.14% | 51/52 | 5 | 91.07% | 98.08% (89.74–99.95%) | 94.44% |
| 0.025 | 52/52 | 3 | 94.55% | 100.00% (93.15–100.00%) | 97.20% | 51/52 | 8 | 86.44% | 98.08% (89.74–99.95%) | 91.89% |
| 0.020 | 52/52 | 3 | 94.55% | 100.00% (93.15–100.00%) | 97.20% | 51/52 | 11 | 82.26% | 98.08% (89.74–99.95%) | 89.47% |
| 0.010 | 52/52 | 22 | 70.27% | 100.00% (93.15–100.00%) | 82.54% | 52/52 | 36 | 59.09% | 100.00% (93.15–100.00%) | 74.29% |

</details>

#### False positives at the default cutoff

| Export | Natural background FPPI | Affected / 97 | Masked CMU FPPI | Affected / 59 |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 0.031 | 3 | 0.017 | 1 |
| `plate-320-fp32` | 0.031 | 3 | 0.051 | 3 |
| `plate-256-int8` | 0.021 | 2 | 0.085 | 5 |
| `plate-256-fp32` | 0.010 | 1 | 0.119 | 7 |

FPPI is false-positive boxes per image at `score > 0.05`. Natural backgrounds consist of `97` visually screened COCO128 scenes without visible plates; masked vehicles cover labeled plates plus an `8 px` margin with RGB `(114, 114, 114)` across the `59` CMU validation and test images (mask edges can trigger detections). Neither convenience control estimates deployment false-alarm rates, and negative-scene FPPI has not yet been measured for the eight VRP exports. Comparison against the YOLOv9-T baselines (`0.557–0.567` natural FPPI) is reported in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#negative-scenes).

### External evaluation

Zero-shot evaluation of the four CMU ONNX exports (verified against [`SHA256SUMS`](SHA256SUMS) at commit `a6c28f0`) on two external CC BY 4.0 test splits without retraining or threshold retuning. Source reports: [`benchmarks/external.json`](benchmarks/external.json) · [`benchmarks/audit.json`](benchmarks/audit.json) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

- **Overlap audit:** All seven CMU test images match AU Parking v4 test images by Roboflow source filename stem and bounding-box coordinates (`IoU ≥ 0.999`), despite pixel differences from AU grayscale/equalization preprocessing. No CMU training or validation stem matched AU or VRP. Within CMU v1, [`benchmarks/audit.json`](benchmarks/audit.json) found `0` exact pixel duplicates across splits, but `10` validation and `2` test photos share 14-digit timestamp prefixes with training photos (possible related captures or batch uploads). Neither external split contained exact grayscale matches or `32 × 32` grayscale Pearson correlation `≥ 0.95` against any of the `200` CMU images; within-split similar scenes were retained (`4` AU and `14` VRP images matched an earlier sample at correlation `≥ 0.95`). Do not pool CMU and AU test sets as independent observations.

#### 1. Vehicle Registration Plates (`test.zip`, VRP)

Source: [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `test.zip` SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`; `882` images, `902` labeled plates, `0` empty scenes). Evaluated zero-shot for the CMU family (see [VRP test accuracy](#vrp-test-accuracy) for in-domain VRP family scores and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#external-test-on-vehicle-registration-plates) for YOLOv9-T 256/384 baselines):

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 68.96% | 30.20% | 33.40% | 47.34% | 85.88% | 56.65% (511/902) | 53.35%–59.92% | 84 | 68.27% |
| `plate-320-fp32` | 67.19% | 28.77% | 32.78% | 47.25% | 83.05% | 54.88% (495/902) | 51.56%–58.16% | 101 | 66.09% |
| `plate-256-int8` | 66.62% | 30.97% | 34.84% | 48.27% | 80.47% | 57.54% (519/902) | 54.24%–60.79% | 126 | 67.10% |
| `plate-256-fp32` | 67.15% | 32.69% | 35.29% | 48.40% | 79.85% | 57.98% (523/902) | 54.68%–61.23% | 132 | 67.18% |

#### Detection accuracy by plate size on VRP

COCO `AP50–95` stratified by annotated box area in source image pixels (`Small`: `< 1,024 px²`, `151` plates; `Medium`: `1,024–9,215 px²`, `707` plates; `Large`: `≥ 9,216 px²`, `44` plates). CMU v1 contains `0` COCO-small plates across all splits, and all four CMU exports score below `3%` AP50–95 on VRP small plates. All twelve exports are shown below with evaluation status labeled (CMU rows from [`benchmarks/external.json`](benchmarks/external.json); VRP rows from [`benchmarks/vrp-test.json`](benchmarks/vrp-test.json)):

| Export | VRP evaluation status | Small (`151`) | Medium (`707`) | Large (`44`) |
|---|---|---:|---:|---:|
| `plate-320-int8` | Zero-shot | 2.35% | 40.39% | 24.58% |
| `plate-320-fp32` | Zero-shot | 1.82% | 39.61% | 25.19% |
| `plate-256-int8` | Zero-shot | 2.68% | 42.51% | 22.18% |
| `plate-256-fp32` | Zero-shot | 2.33% | 43.26% | 21.35% |
| `vrp-256-int8` | In-domain test | 47.84% | 71.51% | 71.68% |
| `vrp-256-fp32` | In-domain test | 48.24% | 71.98% | 72.23% |
| `vrp-320-int8` | In-domain test | 49.17% | 72.48% | 73.61% |
| `vrp-320-fp32` | In-domain test | 49.41% | 72.37% | 73.90% |
| `vrp-480-int8` | In-domain test | 53.50% | 73.30% | 73.44% |
| `vrp-480-fp32` | In-domain test | 54.43% | 73.28% | 73.64% |
| `vrp-640-int8` | In-domain test | 54.88% | 73.65% | 72.63% |
| `vrp-640-fp32` | In-domain test | 55.76% | 73.61% | 71.92% |

#### 2. AU Parking v4 (`test` split) — Full test result

Source: [AU Parking v4 (`au-parking-ffplf/license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), evaluated from the verified GitHub mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (`1,632` files verified). Contains `816` images and `840` labels—grayscale stretched squares with adaptive equalization, of which `657` ground-truth boxes span the full frame. Primary full-split (`all`) result for the CMU exports:

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/840) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 11.55% | 9.05% | 7.69% | 8.80% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-320-fp32` | 11.59% | 9.32% | 7.79% | 8.83% | 67.41% | 10.83% (91/840) | 8.81%–13.13% | 44 | 18.67% |
| `plate-256-int8` | 11.56% | 9.51% | 7.55% | 8.81% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-256-fp32` | 11.42% | 9.28% | 7.38% | 8.51% | 59.48% | 10.83% (91/840) | 8.81%–13.13% | 62 | 18.33% |

<details>
<summary>View AU Parking v4 exploratory scale breakdown and overlap sensitivity check</summary>

#### AU Parking v4 — Exploratory scale breakdown (separate from full test result)

In the overlap sensitivity check ([`benchmarks/sensitivity.json`](benchmarks/sensitivity.json)), excluding the seven CMU-matching stems from `under_half` (`101` images, `124` plates) moved `plate-320-int8` recall from `89/131` (`67.94%`) to `82/124` (`66.13%`). The diagnostic partitions below retain the full AU split:

- **Exploratory `under_half` (`108` images, `131` plates; widest labeled plate `< 50%` of frame width):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/131) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 75.99% | 55.92% | 49.18% | 56.41% | 96.74% | 67.94% (89/131) | 59.23%–75.82% | 3 | 79.82% |
| `plate-320-fp32` | 76.54% | 57.68% | 49.66% | 56.64% | 97.85% | 69.47% (91/131) | 60.82%–77.21% | 2 | 81.25% |
| `plate-256-int8` | 74.97% | 60.81% | 48.08% | 54.05% | 93.68% | 67.94% (89/131) | 59.23%–75.82% | 6 | 78.76% |
| `plate-256-fp32` | 75.11% | 59.85% | 47.53% | 53.51% | 92.86% | 69.47% (91/131) | 60.82%–77.21% | 7 | 79.48% |

- **Exploratory `half_or_more` (`708` images, `709` plates, including the `657` full-frame boxes; widest plate `≥ 50%` of frame width):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/709) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 41 | 0.00% |
| `plate-320-fp32` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 42 | 0.00% |
| `plate-256-int8` | 0.00% | 0.00% | 0.00% | 0.45% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 38 | 0.00% |
| `plate-256-fp32` | 0.00% | 0.00% | 0.00% | 0.20% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 55 | 0.00% |

*(On `half_or_more`, `plate-256-int8` and `plate-256-fp32` recorded non-zero but `< 0.001%` ranked `mAP@50` and `0` true positives above `0.05`.)*

</details>

## Measured performance

Unified single-pass latency and peak RSS for all twelve exports plus RT-DETRv2 FP32 on the `52` CMU validation images are summarized in [Unified comparison of all 12 exports](#unified-comparison-of-all-12-exports) and detailed in [`docs/REFERENCE.md`](docs/REFERENCE.md) ([`benchmarks/reference.json`](benchmarks/reference.json)).

Separately, the four CMU exports and the two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) were benchmarked in a two-pass reversed-order container suite on the same Apple M2 Linux ARM64 platform (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, `118` pooled CMU valid+test samples including ZIP reads; [`benchmarks/comparison.json`](benchmarks/comparison.json)). Timings exclude model startup, HTTP, queueing, and OCR.

| Model | Graph mean (ms) | Pipeline mean (ms) | Pipeline median (ms) | Pipeline p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| `plate-320-int8` | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| `plate-320-fp32` | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| `plate-256-int8` | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| `plate-256-fp32` | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| `YOLOv9-T 256` | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| `YOLOv9-T 384` | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

Graph time includes NMS for the YOLOv9-T end-to-end graphs only; pipeline time includes ZIP read, JPEG decode, letterboxing, normalization, inference, and NMS across all six models. Complete baseline comparisons and reproduction commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

![Latency, average precision, and peak memory on the six-model CMU comparison](docs/comparison.svg)

![CMU validation and external VRP test recall for CMU exports and YOLOv9-T baselines](docs/recall.svg)

### Interpreting the results

- **Timing protocol differences:** [`benchmarks/reference.json`](benchmarks/reference.json) runs one pass over `52` CMU validation images from JPEG decode through postprocessing (excluding ZIP read) for all twelve exports plus RT-DETRv2, whereas [`benchmarks/comparison.json`](benchmarks/comparison.json) pools two reversed passes over `59` CMU images (`118` samples, including ZIP read) for the four CMU exports plus YOLOv9-T. With `52` samples and `0.5 vCPU` quota throttling, tail latency (`p95`) varies with host scheduling (for example, `plate-256-int8` averaged `43.0 ms` in the single-pass reference run versus `27.4 ms` in the two-pass comparison). Earlier validation passes ([`benchmarks/precision.json`](benchmarks/precision.json)) averaged `34.8` and `60.3 ms` for `plate-320-int8` (`26.2` and `29.2 ms` for `plate-256-int8`), and paired INT8 trials ([`benchmarks/results.json`](benchmarks/results.json)) averaged `39.9` and `30.7 ms`.
- **Cross-detector threshold calibration:** The shared `0.05` cutoff was selected on CMU validation data for the local CMU exports; confidence calibration differs across architectures (`YOLOv8n`, `YOLOv9-T`, `RT-DETRv2`) and resolutions, so a single cutoff does not place models at equal precision or recall.
- **Calibration aspect ratio:** All `141` CMU calibration images were `640 × 640` squares resized without `(114, 114, 114)` padding, whereas VRP INT8 calibration used `160` letterboxed training images. Validate non-square aspect ratios, empty scenes, and distant/occluded plates on target cameras.
- **Single-image disagreements on CMU validation:** At `score > 0.05`, `plate-320-fp32` missed two validation plates while the other three CMU exports missed one each; `plate-320-int8` and `plate-256-int8` missed different validation images.

## Intended uses, limitations, and failure modes

- **Intended use:** Local, CPU-only bounding-box localization of vehicle license plates in full-vehicle photographs for downstream OCR or redaction/blurring pipelines.
- **Out-of-scope uses:** Character recognition (OCR), unattended enforcement, ticketing, tolling, access control, surveillance tracking, safety-critical automotive control, or consequential automated decisions without domain validation and human review.
- **Observed limitations and failure modes:**
  - *Pre-cropped or full-frame plates:* On AU Parking v4 `half_or_more` (`708` images, `709` plates, `657` full-frame boxes), all four CMU exports recorded `0/709` recall (`0.00%`, 95% CI `0.00%–0.52%`) and `38–55` false positives. The detectors expect vehicle/scene context around the plate.
  - *Small plates and domain shift (CMU family):* CMU v1 contains `0` COCO-small plates and `141` training images. Zero-shot recall dropped to `54.88%–57.98%` on VRP (`1.82%–2.68%` small-plate AP50–95) and `67.94%–69.47%` on AU `under_half`.
  - *VRP dataset and negative-scene coverage:* The geographic/country distribution of VRP v1 is unverified, VRP test contains `0` plate-free scenes, and negative-scene FPPI has not yet been measured for the eight VRP exports.
  - *Exploratory operating point:* `0.05` was chosen on `52` plate-positive CMU validation images without negative frames; higher cutoffs may be required to suppress background detections or limit downstream OCR calls.
  - *Output limit and EXIF boundary:* The CLI caps outputs at `3` boxes per image (`max_detections` `1..100` in Python) and applies `ImageOps.exif_transpose`; Python callers must pass pre-oriented images.
- **Privacy and ethics:** Vehicle images and license plates can identify individuals and may be regulated as personal data (e.g., under Thailand's PDPA or GDPR). Inference executes locally without uploading images; operators remain responsible for lawful collection, data minimization, access control, and human oversight.

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for the Hugging Face model card and structured evaluation metadata.

## Evaluation and training

### Evaluation commands

Keep all external dataset archives outside the checkout. Accuracy evaluators require `pycocotools==2.0.11` (not listed in `requirements.txt`):

```sh
python -m pip install pycocotools==2.0.11

# CMU v1 single-split latency/match check and full COCO + fixed-cutoff evaluation
python benchmark.py /path/to/cmu.zip --size 320 --precision int8 --split valid
python accuracy.py /path/to/cmu.zip

# VRP test evaluation (all 8 VRP exports) and precision-recall / threshold curves
python vrp_eval.py /path/to/vrp-test.zip
python vrp_curves.py /path/to/vrp-test.zip --output runs/vrp-curves.json
```

Keep test splits strictly out of threshold tuning. Shared 12-export + RT-DETR container benchmarking is documented in [`docs/REFERENCE.md`](docs/REFERENCE.md); external overlap audits (`audit.py`), zero-shot evaluations (`external.py`), sensitivity checks (`sensitivity.py`), and YOLOv9-T container comparisons (`compare.py`, `transfer.py`) are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Training and quantization

Training requires a separate CUDA environment ([`training/requirements.txt`](training/requirements.txt): PyTorch, inference dependencies, Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`) and the upstream checkpoint [`yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) (SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`):

- **CMU family ([`training/train.py`](training/train.py)):** Validates exact CMU v1 split counts (`141` train, `52` valid) and `640 × 640` `.jpg` inputs (normalized training archive SHA-256 recorded in [`benchmarks/results.json`](benchmarks/results.json)), disables third-party Ultralytics trackers, trains for `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, seed `17`, `patience=5`, `amp=False`, `fliplr=0`, `flipud=0`, `mosaic=0`, `close_mosaic=0`; `best.pt` selected at epoch `13` in [`training/320.csv`](training/320.csv) and [`training/256.csv`](training/256.csv)), exports opset-17 FP32 (`runs/<size>/fit/weights/best.onnx`), and runs static MinMax QDQ INT8 quantization calibrated on the `141` training images (`runs/<size>/detector-int8.onnx`; `63/64` `Conv` nodes quantized, `/model.22/dfl/conv/Conv` kept in FP32). Writes to `runs/<size>` (`exist_ok=False`):

  ```sh
  python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
  python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256
  ```

- **VRP family ([`training/train_vrp.py`](training/train_vrp.py), [`training/quantize_vrp.py`](training/quantize_vrp.py)):** Prepares deduplicated VRP splits (`valid` before `train`: `1,765` validation, `6,176` training), fine-tunes `yolov8n.pt` separately at `256`, `320`, `480`, and `640` on CUDA for `15` epochs (`AdamW`, `lr0=0.001`, batch `64`, seed `17`, `patience=5`, mixed precision, no mosaic or flips; pre-quantization validation logs in [`training/vrp-256.csv`](training/vrp-256.csv), [`training/vrp-320.csv`](training/vrp-320.csv), [`training/vrp-480.csv`](training/vrp-480.csv), and [`training/vrp-640.csv`](training/vrp-640.csv)), exports opset-17 FP32 ONNX, and applies CPU static MinMax QDQ INT8 quantization calibrated on `160` deterministically sampled (`seed=17`) letterboxed training images (`63/64` `Conv` nodes quantized, `/model.22/dfl/conv/Conv` kept in FP32):

  ```sh
  python training/train_vrp.py prepare --zips-dir /path/to/vrp-archives --work-dir runs/vrp
  python training/train_vrp.py train --work-dir runs/vrp --base /path/to/yolov8n.pt --sizes 256 320 480 640
  python training/quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS
  ```

### Rebuilding and verifying the exports

The FP32 exports record PyTorch `2.14.1` as the ONNX producer; known package versions are captured in [`benchmarks/environment.json`](benchmarks/environment.json) (original GPU model, CUDA driver, and full lockfile were not recorded). GPU and library differences can change reproduced weights. Stage packaged exports outside `models/` and verify graph complexity and digests before replacing published weights:

```sh
python training/environment.py --mode runtime --output runs/environment.json
python training/complexity.py --check benchmarks/complexity.json
python training/complexity.py --family vrp --check benchmarks/vrp-complexity.json
python training/package.py package --runs-dir runs --models-dir runs/staged/models --sha256sums runs/staged/SHA256SUMS --log runs/staged/packaging-log.json
```

[`benchmarks/packaging.json`](benchmarks/packaging.json) verifies that stamping only the ONNX `description` field reproduces the published CMU bytes exactly, and [`benchmarks/vrp-packaging.json`](benchmarks/vrp-packaging.json) records the corresponding source, serialized graph, and packaged SHA-256 digests for all eight VRP exports (pass `--verify-vrp-packaging benchmarks/vrp-packaging.json` to `training/quantize_vrp.py` when verifying original pre-packaging VRP exports). Static graph complexity reports are maintained in [`benchmarks/complexity.json`](benchmarks/complexity.json) (CMU) and [`benchmarks/vrp-complexity.json`](benchmarks/vrp-complexity.json) (VRP).

## License and attribution

- **Code and weights:** [GNU AGPL v3](LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) via fine-tuning, ONNX export, and quantization; see [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training and in-domain evaluation datasets:**
  - **CMU family:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (polygon labels converted to enclosing rectangles; source imagery excluded).
  - **VRP family:** Augmented Startups, [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [`keremberke/license-plate-object-detection` (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data).
- **External zero-shot evaluation datasets (CMU family):**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - Vehicle Registration Plates v1 (`test.zip` at `a51194c7`), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Negative control background sample:** [Ultralytics COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) (`97` selected scenes without visible plates).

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

Point coding agents to [`AGENTS.md`](AGENTS.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md). Changes to preprocessing, weights, or evaluation reports require verifying [`SHA256SUMS`](SHA256SUMS), running `python -m unittest -q`, evaluating the affected exports across all four CMU and/or eight VRP models, and maintaining synchronization between `README.md` and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

[Model card](docs/MODEL_CARD.md) · [Shared timing & RT-DETR](docs/REFERENCE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md)
