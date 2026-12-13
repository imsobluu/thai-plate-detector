---
license: agpl-3.0
pipeline_tag: object-detection
base_model: Ultralytics/YOLOv8
base_model_relation: finetune
tags:
  - onnx
  - onnxruntime
  - yolov8
  - object-detection
  - license-plate-detection
  - thai-license-plates
  - thailand
  - int8
  - fp32
  - cpu
---

# Thai plate detector

Six YOLOv8n detectors locate plates in vehicle photos. All resolutions are available as static INT8 and FP32 ONNX exports for single-threaded CPU inference. The Python library returns pixel boxes and confidence scores. A separate OCR model reads the plate characters.

> **Source:** This document is maintained at [`docs/MODEL_CARD.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/MODEL_CARD.md) in the [GitHub repository](https://github.com/imsobluu/thai-plate-detector) and published as the Hugging Face model card on [`imsobluu/thai-plate-detector`](https://huggingface.co/imsobluu/thai-plate-detector).

## Model details

| Property | Value |
|---|---|
| **Task** | Single-class object detection (`plate`, label ID `0`) |
| **Base architecture** | [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) (`yolov8n.pt`, COCO pretrained) |
| **CMU variants** | `plate-320-int8.onnx` *(default)*, `plate-320-fp32.onnx`, `plate-256-int8.onnx`, `plate-256-fp32.onnx` |
| **VRP variants** | `vrp-{256,320,480,640}-{int8,fp32}.onnx` |
| **Export format** | ONNX opset 17; static MinMax QDQ INT8 (`QInt8` activations, symmetric per-channel `QInt8` weights on 63/64 `Conv` nodes; `/model.22/dfl/conv/Conv` kept in FP32) and FP32 |
| **Input tensor** | `images`: `float32` NCHW `[1, 3, S, S]` (`S ∈ {256, 320, 480, 640}`), RGB, bilinear aspect-preserving resize centered on `(114, 114, 114)` padding, scaled by `1 / 255` |
| **Output tensor** | `output0`: `float32` `[1, 5, N]` (`N = 2100` at `320`, `N = 1344` at `256`, `4725` at `480`, `8400` at `640`), channels `[cx, cy, w, h, score]` in input-tensor pixels |
| **Inference runtime** | ONNX Runtime CPU (`onnxruntime==1.31.1`, `CPUExecutionProvider`, 1 intra/inter thread, `ORT_SEQUENTIAL`, spinning disabled) |
| **CMU training & calibration data** | [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) (`141` training images / `142` boxes; `52` validation images / `52` boxes; `7` test images held out) |
| **Integrity manifest** | [`SHA256SUMS`](https://github.com/imsobluu/thai-plate-detector/blob/main/SHA256SUMS) (verified by [`detect.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/detect.py) before loading) |
| **License** | [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE) |
| **Repositories** | [GitHub (`imsobluu/thai-plate-detector`)](https://github.com/imsobluu/thai-plate-detector) · [Hugging Face (`imsobluu/thai-plate-detector`)](https://huggingface.co/imsobluu/thai-plate-detector) |

## VRP models

These eight exports use [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) from Augmented Startups ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), via the [pinned COCO archives](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data). Each size was fine-tuned separately from YOLOv8n on 6,176 images for 15 epochs on a Colab T4. We selected checkpoints on 1,765 validation images and calibrated INT8 with 160 letterboxed training images. The country mix is unverified.

```sh
python detect.py photo.jpg --family vrp --size 480 --precision int8
```

In Python, use `session(480, "int8", family="vrp")`. The default remains CMU 320 INT8. Choose a size trained for your intended use and test it on your camera footage.

### VRP test accuracy

Each row measures the linked ONNX file on **882 test images with 902 labeled plates**. Precision, recall and F1 use score > 0.05, up to three boxes and IoU ≥ 0.50. COCO AP uses up to 100 boxes and a score floor of zero. Both apply NMS at IoU 0.45.

| Download | AP50 | AP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| [256 INT8](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-256-int8.onnx) | 96.35% | 67.95% | 91.17% | 96.12% | 93.58% |
| [256 FP32](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-256-fp32.onnx) | 96.39% | 68.34% | 91.54% | 96.01% | 93.72% |
| [320 INT8](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-320-int8.onnx) | 97.04% | 68.86% | 93.08% | 96.90% | 94.95% |
| [320 FP32](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-320-fp32.onnx) | 97.41% | 69.02% | 93.18% | 97.01% | 95.06% |
| [480 INT8](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-480-int8.onnx) | 97.90% | 70.28% | 96.93% | 97.89% | 97.41% |
| [480 FP32](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-480-fp32.onnx) | 97.92% | 70.54% | 96.82% | 97.78% | 97.30% |
| [640 INT8](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-640-int8.onnx) | 98.71% | 70.66% | 94.26% | 98.23% | 96.20% |
| [640 FP32](https://github.com/imsobluu/thai-plate-detector/blob/main/models/vrp-640-fp32.onnx) | 98.69% | 70.84% | 93.86% | 98.34% | 96.05% |

[Full test results](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json) include AP75, size breakdowns and 95% exact binomial intervals. Near-duplicate scenes and multiple plates per photo can make those intervals optimistic. To reproduce the evaluation, install `pycocotools==2.0.11` alongside the runtime requirements and run [`python vrp_eval.py /path/to/test.zip`](https://github.com/imsobluu/thai-plate-detector/blob/main/vrp_eval.py).

### LH field comparison

The private LH sample contains 41 validation photos and 38 test photos from three groups per split. The existing RT-DETR detector supplied the reference crops. A separate reader returned normalized plate text on 12 photos per split. **OCR agreement** counts identical lists of normalized readings on those photos. A mismatch can reflect an error by either system. Human-verified accuracy and downstream case outcomes remain unknown.

| Export | Mean / p95 ms | Peak MiB | Matched boxes, test / 50 | Extra boxes, test | OCR agreement, validation / test |
|---|---:|---:|---:|---:|---:|
| 256 INT8 | 35.7 / 69.8 | 96.0 | 18 | 60 | 11/12 · 11/12 |
| 256 FP32 | 68.1 / 96.3 | 98.8 | 18 | 57 | 10/12 · 11/12 |
| 320 INT8 | 52.6 / 85.1 | 97.8 | 21 | 28 | 10/12 · 11/12 |
| 320 FP32 | 98.4 / 159.6 | 103.9 | 20 | 38 | 11/12 · 11/12 |
| 480 INT8 | 91.8 / 116.7 | 117.3 | 17 | 18 | 11/12 · 11/12 |
| 480 FP32 | 173.8 / 208.6 | 118.7 | 18 | 21 | 11/12 · 11/12 |
| 640 INT8 | 127.8 / 171.4 | 148.2 | 19 | 26 | 12/12 · 10/12 |
| 640 FP32 | 270.7 / 291.8 | 140.2 | 20 | 32 | 12/12 · 11/12 |

At the shared 0.05 cutoff, **256 INT8** was fastest. **480 INT8** produced fewer unmatched boxes with the same test OCR agreement. Additional crops can increase OCR cost. The small sample limits conclusions about other cameras.

The [aggregate LH report](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-lh.json) covers single-threaded CPU inference on Linux ARM64 with 0.5 vCPU, 512 MiB and no swap. After four warmups, each export processed the validation photos three times (123 timings). Latency includes decoding, resize, inference and NMS. Disk reads, OCR and queue time are excluded. Extra boxes have no reference match. The cutoff was fixed across sizes for this comparison. The 256 INT8 model had previously been evaluated on this test split at 0.50.

Training logs for [256](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-256.csv), [320](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-320.csv), [480](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-480.csv) and [640](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-640.csv) report validation metrics before quantization. The runs used AdamW, initial learning rate 0.001, batch size 64, seed 17, mixed precision, and no mosaic or flips. The exported graph is unchanged by the release metadata update.

## Model variants and tradeoff summary

The following comparisons and training notes cover the **CMU family**. VRP is an external evaluation set for CMU and an in-domain test for the [VRP family](#vrp-models).

| Export | MiB | Conv GFLOPs | Mean / p95 ms | RSS MiB | CMU AP50–95 | VRP AP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| [320 INT8](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-int8.onnx) | 3.17 | 2.021 | 44.3 / 86.6 | 96.7 | 79.46% | 33.40% |
| [320 FP32](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-fp32.onnx) | 11.55 | 2.021 | 80.5 / 102.6 | 109.3 | 79.61% | 32.78% |
| [256 INT8](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-int8.onnx) | 3.15 | 1.293 | 27.4 / 67.6 | 94.2 | 77.43% | 34.84% |
| [256 FP32](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-fp32.onnx) | 11.54 | 1.293 | 57.6 / 98.4 | 104.1 | 78.28% | 35.29% |

**For unfamiliar cameras**, compare against YOLOv9-T 384 before deploying. At a shared score cutoff of 0.05 it found 862 of 902 plates on VRP, versus 511 for 320 INT8. The tradeoff was higher CMU pipeline latency (153.6 vs 44.3 ms). The baselines' training overlap with VRP is unknown.

All four CMU exports have **3,005,827 learned parameters** after fusion. [Nominal compute](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/complexity.json) counts convolution only, at two operations per multiply-accumulate for either precision. The 256 and 320 models use 0.647 and 1.010 GMAC per image respectively. INT8 reduces storage and changes arithmetic precision. It leaves the operation count unchanged.

Times cover ZIP read through filtered boxes on Linux ARM64, 0.5 vCPU and 512 MiB. AP uses 52 CMU validation images and 882 external Vehicle Registration Plates (VRP) test images. See the [six-model comparison](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md) for timing boundaries, negative scenes, baselines and raw results.

![Latency, average precision and memory](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/comparison.svg)

## Quickstart

### Download weights from Hugging Face

Fetch a single ONNX file using `huggingface_hub` (Hugging Face stores `> 10 MiB` FP32 exports via Git LFS/Xet):

```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="imsobluu/thai-plate-detector",
    filename="models/plate-320-int8.onnx",
)
```

### Run CLI or Python inference locally

Requires Python 3.12 with [`requirements.txt`](https://github.com/imsobluu/thai-plate-detector/blob/main/requirements.txt) (`numpy==2.5.5`, `onnxruntime==1.31.1`, `Pillow==13.0.0`):

```sh
git clone https://github.com/imsobluu/thai-plate-detector.git
cd thai-plate-detector
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q
python detect.py photo.jpg --size 320 --precision int8 --threshold 0.05
```

| CLI flag | Default | Valid values |
|---|---|---|
| `--family` | `cmu` | `cmu`, `vrp` |
| `--size` | `320` | Both families support `256` and `320`. VRP also supports `480` and `640`. |
| `--precision` | `int8` | `int8`, `fp32` |
| `--threshold` | `0.05` | Float in `[0, 1]` (keeps scores strictly `> threshold`) |

The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with `width`, `height`, and up to three `plates`, each containing `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels):

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

From Python, reuse one `InferenceSession` across images and pass an already oriented `PIL.Image` (`detect()` does not apply EXIF rotation; `max_detections` defaults to `3` and accepts integers `1..100`):

```python
from PIL import Image, ImageOps
from detect import detect, session

runtime = session(size=320, precision="int8")
with Image.open("photo.jpg") as src:
    plates = detect(
        runtime,
        ImageOps.exif_transpose(src),
        threshold=0.05,
        max_detections=3,
    )
```

> **Operating point notice:** The default `0.05` confidence threshold is exploratory and derived from `52` plate-positive validation images. Validate and retune `--threshold` on your own images before deployment.

## Intended uses and out-of-scope uses

### Intended uses

- Local, CPU-only bounding-box localization of Thai vehicle license plates in full-vehicle photographs.
- Cropping candidate plate regions for a separate downstream OCR model or privacy-preserving blurring/redaction workflow on memory- and CPU-constrained hosts.
- Reproducible baseline benchmarking of small-resolution FP32 vs. static QDQ INT8 YOLOv8n exports on CPU.

### Out-of-scope uses

- **Plate character reading (OCR):** These models locate bounding boxes only and do not transcribe text, provinces, or plate categories.
- **Unattended enforcement or consequential automation:** Do not deploy for automated ticketing, tolling, gate access denial, law enforcement, or vehicle tracking without domain-specific validation, error monitoring, and human review.
- **Pre-cropped or full-frame plate inputs:** Empirically, all four CMU exports missed `709/709` plates (`0.00%` recall) on the AU Parking v4 `half_or_more` slice where plates occupied `≥ 50%` of frame width (including `657` full-frame boxes).
- **Unvalidated domain shifts or empty-scene streams:** We have limited evidence on negative scenes and no dedicated validation for nighttime/low-light CCTV, heavy rain/motion blur, or dense multi-vehicle scenes with more than three plates (unless `max_detections` is raised in Python and re-validated).
- **Safety-critical or real-time automotive control systems.**

## Evaluation results

This section evaluates the CMU exports. See [VRP test accuracy](#vrp-test-accuracy) for the VRP-trained exports.

### In-domain evaluation (CMU Thailand License Plates v1)

Each CMU v1 validation (`52` images, `52` plates) and test (`7` images, `7` plates) image is a `640 × 640` square containing one labeled plate and no empty scenes. Exact 95% Clopper-Pearson binomial confidence intervals are reported for recall to make small-sample uncertainty explicit (in particular, `7/7` on test spans `59.04%–100.00%`). Source report: [`benchmarks/accuracy.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json).

| Split | Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/N) | Recall 95% CI | FP | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (`N = 52`) | 320 INT8 | 99.93% | 92.89% | 79.46% | 82.31% | 100.00% | 98.08% (51/52) | 89.74%–99.95% | 0 | 99.03% |
| Validation (`N = 52`) | 320 FP32 | 99.93% | 95.47% | 79.61% | 82.88% | 100.00% | 96.15% (50/52) | 86.79%–99.53% | 0 | 98.04% |
| Validation (`N = 52`) | 256 INT8 | 99.59% | 97.38% | 77.43% | 82.12% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Validation (`N = 52`) | 256 FP32 | 99.47% | 97.27% | 78.28% | 82.69% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Test (`N = 7`) | 320 INT8 | 100.00% | 100.00% | 75.95% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | 320 FP32 | 100.00% | 100.00% | 78.10% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | 256 INT8 | 100.00% | 100.00% | 80.00% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | 256 FP32 | 100.00% | 100.00% | 79.03% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |

**Protocol:** Precision, recall, and F1 match the CLI operating point (`score > 0.05`, top 3 boxes, greedy one-to-one IoU `≥ 0.50`). COCO single-class `mAP@50`, `mAP@75`, `mAP@50–95`, and `AR@100` rank up to `100` boxes per image with `score > 0`, which includes low-confidence boxes hidden by the CLI cutoff (so `mAP@50` can exceed recall at `> 0.05`). Both protocols use NMS at IoU `0.45`. macOS and Linux ARM64 (0.5 vCPU, 512 MiB) runs of [`accuracy.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/accuracy.py) produced identical scores.

### Threshold sweep and uncertainty

The default `0.05` threshold was selected empirically from the CMU v1 validation cutoff sweep in [`benchmarks/results.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results.json) (recorded for `320 INT8` and `256 INT8`; FP32 threshold sweeps were not recorded in that file):

- On CMU v1 validation (`N = 52`), several true-positive plate detections receive raw scores below `0.20`. Raising the threshold from `0.05` to `0.20` lowers `320 INT8` recall from `51/52` (`98.08%`, 95% CI `89.74%–99.95%`) to `46/52` (`88.46%`, 95% CI `76.56%–95.65%`) with `0` extra boxes, and lowers `256 INT8` recall from `51/52` to `47/52` (`90.38%`, 95% CI `78.97%–96.80%`).
- For `320 INT8`, `0.04` and `0.05` sit on the empirical validation plateau yielding `51/52` matches and `0` extra boxes (`99.03%` F1). Moving below `0.04` introduces false positives (`2` extra at `0.03`; `3` extra at `0.025–0.02` when recovering `52/52`; `22` extra at `0.01`).
- For `320 FP32`, `mAP@50` matches `320 INT8` (`99.93%`) while recall at `score > 0.05` is `50/52` (`96.15%`, 95% CI `86.79%–99.53%`), showing empirically that its two missed plates remain ranked above background with scores `≤ 0.05`.
- Because all `52` validation images contain a plate and no negative (plate-free) images were included, `0.05` is an exploratory cutoff. Validate it on target cameras.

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

### False positives at the default cutoff

| Export | Background FPPI | Affected / 97 | Masked FPPI | Affected / 59 |
|---|---:|---:|---:|---:|
| 320 INT8 | 0.031 | 3 | 0.017 | 1 |
| 320 FP32 | 0.031 | 3 | 0.051 | 3 |
| 256 INT8 | 0.021 | 2 | 0.085 | 5 |
| 256 FP32 | 0.010 | 1 | 0.119 | 7 |

FPPI means false positive boxes per image. We visually selected 97 COCO128 scenes without visible plates and separately covered the labeled plates in 59 CMU photos. Mask edges can trigger detections. These small samples cannot establish false alarm rates on deployment cameras. See the [protocol and controls](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

### External evaluations (zero-shot)

**CMU test and AU Parking overlap.** All seven CMU test images match AU Parking images by source filename stem and plate box coordinates, even though the pixels differ. No CMU training stem matched AU or VRP. The [overlap audit](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/audit.json) found no exact pixel duplicates across CMU splits. However, 10 validation photos and two test photos shared timestamp prefixes with training photos. This can indicate related captures or batch uploads. Do not pool these results as independent observations. The recall intervals assume independent trials and may understate uncertainty.

[Full external results](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json) · [Evaluation and audit instructions](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md)

All four CMU ONNX exports (evaluated at repository revision [`a6c28f0`](https://github.com/imsobluu/thai-plate-detector/tree/a6c28f0), matching all four SHA-256 digests in [`SHA256SUMS`](https://github.com/imsobluu/thai-plate-detector/blob/main/SHA256SUMS)) were tested without retraining on two external CC BY 4.0 test splits on local macOS CPU. Each dataset was scored separately using the identical protocol as [`accuracy.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/accuracy.py): COCO single-class bbox AP/AR (`score > 0`, `maxDets = 100`) and fixed-cutoff precision/recall/F1 (`score > 0.05`, top 3, greedy IoU `≥ 0.50`), both with NMS `0.45`.

- **Overlap screening:** Neither external split contained exact grayscale pixel matches or `32 × 32` grayscale Pearson correlation `≥ 0.95` against any of the `200` CMU v1 images, and neither contained exact duplicates within its split. Similar scenes within each split were retained (`4` AU and `14` VRP images matched at least one earlier image in the same split at correlation `≥ 0.95`). This screen does not rule out common upstream sources or related frames.

#### 1. Vehicle Registration Plates (`test.zip`, VRP)

- **Source:** [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) (`test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Composition:** `882` images with `902` labeled plates; no empty scenes; country distribution unverified.

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 68.96% | 30.20% | 33.40% | 47.34% | 85.88% | 56.65% (511/902) | 53.35%–59.92% | 84 | 68.27% |
| 320 FP32 | 67.19% | 28.77% | 32.78% | 47.25% | 83.05% | 54.88% (495/902) | 51.56%–58.16% | 101 | 66.09% |
| 256 INT8 | 66.62% | 30.97% | 34.84% | 48.27% | 80.47% | 57.54% (519/902) | 54.24%–60.79% | 126 | 67.10% |
| 256 FP32 | 67.15% | 32.69% | 35.29% | 48.40% | 79.85% | 57.98% (523/902) | 54.68%–61.23% | 132 | 67.18% |

#### Detection accuracy by plate size on VRP

**Small plates are a weak point.** No CMU training or evaluation plate fell into the COCO small category. On VRP, all four CMU models scored below 3% AP50–95 for small plates. Test distant plates on your target cameras before relying on the detector.

| Export | Small (151) | Medium (707) | Large (44) |
|---|---:|---:|---:|
| 320 INT8 | 2.35% | 40.39% | 24.58% |
| 320 FP32 | 1.82% | 39.61% | 25.19% |
| 256 INT8 | 2.68% | 42.51% | 22.18% |
| 256 FP32 | 2.33% | 43.26% | 21.35% |

The columns show AP50–95 by annotated box area in the source image. Small boxes cover less than 1,024 pixels², medium boxes cover 1,024 to under 9,216 pixels² and large boxes cover at least 9,216 pixels².

#### 2. AU Parking v4 (`test` split) — Full test result (`all`)

- **Source:** [AU Parking v4 (`au-parking-ffplf/license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j) on Roboflow Universe
- **Verified mirror:** [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (all `1,632` image and label files verified against the Git tree)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Composition:** `816` images and `840` labels; grayscale stretched squares with adaptive equalization; `657` labeled boxes span the entire frame. **Use this `all` table as the primary AU Parking v4 test result:**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/840) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 11.55% | 9.05% | 7.69% | 8.80% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| 320 FP32 | 11.59% | 9.32% | 7.79% | 8.83% | 67.41% | 10.83% (91/840) | 8.81%–13.13% | 44 | 18.67% |
| 256 INT8 | 11.56% | 9.51% | 7.55% | 8.81% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| 256 FP32 | 11.42% | 9.28% | 7.38% | 8.51% | 59.48% | 10.83% (91/840) | 8.81%–13.13% | 62 | 18.33% |

#### AU Parking v4 — Exploratory scale breakdown (separate from full test result)

As a [sensitivity check](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/sensitivity.json), we excluded the seven CMU matches from the 108 AU photos where the widest plate occupies less than half the image width. For 320 INT8, recall went from 89/131 (67.94%) to 82/124 (66.13%). The tables below keep the original partitions.

Because `657` of `840` AU test labels span the entire frame, AU Parking v4 `test` was also partitioned exploratorily by widest labeled plate relative to frame width (`under_half`: `< 50%` of frame width; `half_or_more`: `≥ 50%` of frame width). These exploratory groups are reported strictly separately from the full test result above:

- **Exploratory `under_half` (`108` images, `131` plates):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/131) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 75.99% | 55.92% | 49.18% | 56.41% | 96.74% | 67.94% (89/131) | 59.23%–75.82% | 3 | 79.82% |
| 320 FP32 | 76.54% | 57.68% | 49.66% | 56.64% | 97.85% | 69.47% (91/131) | 60.82%–77.21% | 2 | 81.25% |
| 256 INT8 | 74.97% | 60.81% | 48.08% | 54.05% | 93.68% | 67.94% (89/131) | 59.23%–75.82% | 6 | 78.76% |
| 256 FP32 | 75.11% | 59.85% | 47.53% | 53.51% | 92.86% | 69.47% (91/131) | 60.82%–77.21% | 7 | 79.48% |

- **Exploratory `half_or_more` (`708` images, `709` plates, including the `657` full-frame boxes):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/709) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 41 | 0.00% |
| 320 FP32 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 42 | 0.00% |
| 256 INT8 | 0.00% | 0.00% | 0.00% | 0.45% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 38 | 0.00% |
| 256 FP32 | 0.00% | 0.00% | 0.00% | 0.20% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 55 | 0.00% |

*(On `half_or_more`, `256 INT8` and `256 FP32` recorded non-zero but `< 0.001%` ranked `mAP@50` and `0` true positives above `0.05`.)*

### Latency, memory, and resource footprint

We measured all six exports in separate containers on an Apple M2 running Linux ARM64 with one ONNX Runtime thread, 0.5 vCPU, 512 MiB and no swap. Each export ran twice in opposite orders. The mean and p95 pool 118 timed images after warmup. Time excludes model startup, HTTP, queueing and OCR.

| Export | Graph mean ms | Pipeline mean ms | Median ms | p95 ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 320 INT8 | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| 320 FP32 | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| 256 INT8 | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| 256 FP32 | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| YOLOv9-T 256 | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| YOLOv9-T 384 | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

Graph time includes NMS for the [Open Image Models](https://github.com/ankandrew/open-image-models) baselines only. Pipeline time includes decoding, letterboxing, inference and filtering for all models. [Full results and reproduction commands](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md) include a separate comparison of all six detectors on VRP.

![CMU and external VRP recall](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/recall.svg)

At the shared cutoff, both baselines found more plates on VRP. The training overlap of those models with the evaluation datasets is unknown. The 0.05 cutoff was selected using CMU validation data for the local models. Scores across detectors may differ in calibration.

## Limitations, failure modes, and ethical considerations

### Known limitations and observed failure modes

1. **Failure on pre-cropped / full-frame plates (`≥ 50%` width):** Across `708` images (`709` plates, `657` full-frame boxes) in the AU Parking v4 `half_or_more` slice, all four CMU exports achieved `0/709` recall (`0.00%`, 95% CI `0.00%–0.52%`) while producing `38–55` false positives. The detectors require vehicle/scene context around the plate.
2. **Domain, color, and preprocessing shift:** Zero-shot recall dropped from `98.08%` on CMU v1 validation to `54.88%–57.98%` on VRP (`mAP@50` `66.62%–68.96%`, `mAP@75` `28.77%–32.69%`) and `67.94%–69.47%` on AU `under_half` (grayscale, stretched squares with adaptive equalization). Expect reduced accuracy on unseen camera angles, weather, lighting, non-Thai plates, or heavily preprocessed imagery without fine-tuning.
3. **Small training and in-domain test sets:** Training used `141` `640 × 640` CMU v1 images (`142` boxes), validation `52` images (`52` boxes), and test only `7` images (`7` boxes). In-domain test recall (`7/7`) has a wide exact 95% CI (`59.04%–100.00%`).
4. **Exploratory `0.05` threshold and limited negative testing:** Neither CMU v1, VRP, nor AU Parking v4 contains empty plate-free scenes. Deploying at `threshold=0.05` on frames without vehicles or plates can produce false positives; calibrate the threshold on negative imagery from your target domain.
5. **No letterbox padding during INT8 calibration:** All `141` calibration images were `640 × 640` squares resized directly to `(S, S)` without `(114, 114, 114)` padding. Non-square aspect ratios (wide landscape or tall portrait photos) were not represented during static INT8 calibration and should be verified separately.
6. **Top-3 CLI output cap and EXIF boundary:** `detect.py` CLI returns at most `3` detections per image (Python `detect()` allows `max_detections` up to `100`). Only the CLI applies `ImageOps.exif_transpose`; Python callers must pass pre-oriented images.

### Privacy, legal, and ethical considerations

- **Personal data:** Vehicle images and license plates can identify vehicle owners or drivers and may be regulated as personal data (for example, under Thailand's Personal Data Protection Act (PDPA), GDPR, or comparable local regulations).
- **Local-only processing:** These exports execute locally on CPU without transmitting images to external services. Deployers remain responsible for lawful collection, notice/consent where applicable, data minimization, retention limits, and secure storage of imagery and downstream OCR outputs.
- **Human oversight:** Do not rely on automated detections alone for high-stakes or consequential outcomes (such as fines, access revocation, or legal evidence); include human verification and domain-specific auditing.

## Training details and reproducibility

These instructions rebuild the CMU family. For VRP, see the [training logs and configuration](#lh-field-comparison).

### Training and quantization procedure

Each resolution (`320` and `256`) was trained independently on CUDA using [`training/train.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/train.py):

- **Pretrained checkpoint:** [`yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt), verified against SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
- **Dataset & split enforcement:** [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) YOLOv8 ZIP (normalized training archive SHA-256 `cba51c861519aae0f1bd9f6b1d946e306fa06f497de8b6f8b9a8c88b07119189` recorded in [`benchmarks/results.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results.json)). `prepare()` enforces `141` train and `52` validation `640 × 640` `.jpg` images, converts polygon annotations to enclosing axis-aligned bounding boxes, and excludes the `7`-image `test` split.
- **Hyperparameters & environment:** PyTorch + CUDA, inference dependencies from [`requirements.txt`](https://github.com/imsobluu/thai-plate-detector/blob/main/requirements.txt), Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`. Trained for `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, `seed=17`, `patience=5`, `amp=False`, `fliplr=0`, `flipud=0`, `mosaic=0`, `close_mosaic=0`), with third-party Ultralytics tracker integrations disabled. Best checkpoint `best.pt` occurred at epoch `13` for both resolutions ([`training/320.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/320.csv), [`training/256.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/256.csv)).
- **ONNX export & static INT8 QDQ quantization:** `best.pt` exported to FP32 ONNX (`opset=17`, `simplify=False`, `dynamic=False`, `half=False`, `nms=False`, `batch=1`). Static quantization (`quant_pre_process` + `quantize_static`, `QuantFormat.QDQ`, MinMax calibration on the `141` training images only) quantizes activations (`QInt8`) and per-channel symmetric weights (`QInt8`) for `63` of `64` `Conv` nodes while keeping `/model.22/dfl/conv/Conv` in FP32, followed by `onnx.checker.check_model(..., full_check=True)`.
- Use [the packaging script](https://github.com/imsobluu/thai-plate-detector/blob/main/training/package.py) to stamp the ONNX description and regenerate digests in a staging directory. We verified all four original exports reproduce the published bytes after changing only that metadata field. [Original and published hashes](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/packaging.json).

### Reproduction commands

```sh
# 1. Verify shipped weights and unit tests
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q

# 2. Reproduce COCO + fixed-cutoff accuracy report on CMU v1
python -m pip install pycocotools==2.0.11
python accuracy.py /path/to/cmu.zip

# 3. Run single-split latency & match count check (validation split)
python benchmark.py /path/to/cmu.zip --size 320 --precision int8 --split valid

# 4. Rebuild weights on CUDA (writes to runs/320 and runs/256, exist_ok=False)
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256
```

### Rebuilding and verifying the exports

Install [training dependencies](https://github.com/imsobluu/thai-plate-detector/blob/main/training/requirements.txt) in a separate CUDA environment. The FP32 files identify PyTorch 2.14.1 as the exporter. The [verified environment](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/environment.json) records known software versions. The original GPU model, CUDA driver and complete environment lock were not recorded. Capture versions for new runs and stage the exports outside the shipped model directory.

```sh
python training/environment.py --mode runtime --output runs/environment.json
python training/complexity.py --check benchmarks/complexity.json
python training/package.py package --runs-dir runs --models-dir runs/staged/models --sha256sums runs/staged/SHA256SUMS --log runs/staged/packaging-log.json
```

The complexity check covers the published models. Run the packaging command after both training jobs have finished. Review the staged digests and rerun evaluation before replacing any published weights.

## License, attribution, and citation

- **License:** [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) via fine-tuning, ONNX export, and static quantization; see [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training & in-domain evaluation dataset:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygon annotations were converted to enclosing rectangles; source images and labels are not redistributed in this repository.
- **External evaluation datasets for CMU**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), evaluated via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - Vehicle Registration Plates (`test.zip`), [`keremberke/license-plate-object-detection` (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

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

When reporting results from derived work, please also credit Ultralytics YOLOv8 and the relevant CC BY 4.0 dataset authors listed above.

---

[GitHub repository](https://github.com/imsobluu/thai-plate-detector) · [Developer README](https://github.com/imsobluu/thai-plate-detector/blob/main/README.md) · [Architecture](https://github.com/imsobluu/thai-plate-detector/blob/main/ARCHITECTURE.md) · [Agent guide](https://github.com/imsobluu/thai-plate-detector/blob/main/AGENTS.md) · [Contributing](https://github.com/imsobluu/thai-plate-detector/blob/main/CONTRIBUTING.md)
