# Thai plate detector

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-imsobluu%2Fthai--plate--detector-yellow)](https://huggingface.co/imsobluu/thai-plate-detector)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](#quickstart)

Find license plates in vehicle photos on a CPU. The six YOLOv8n detectors return boxes and scores. Reading the characters requires a separate OCR model.

- **Start with CMU 320 INT8** for 51 matches out of 52 validation plates, with no extra boxes.
- **Choose CMU 256 INT8 for speed** at 27.4 ms per image on a half CPU core. It found 51 plates with two extra boxes.
- **Try the [VRP family](#vrp-models)** for four input sizes from 256 to 640.
- **Check your camera footage first.** On the external Vehicle Registration Plates (VRP) set, CMU 320 INT8 found 511 of 902 plates. It missed every plate in the AU Parking group with large annotations.
- **Use locally** with Python and ONNX Runtime. The loader verifies the model checksum before inference.
- **Inspect the evidence** in the [comparison](docs/BENCHMARKS.md), [accuracy evaluation](#detection-accuracy) and [Hugging Face model card](docs/MODEL_CARD.md).

## Choose a model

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
| [256 INT8](models/vrp-256-int8.onnx) | 96.35% | 67.95% | 91.17% | 96.12% | 93.58% |
| [256 FP32](models/vrp-256-fp32.onnx) | 96.39% | 68.34% | 91.54% | 96.01% | 93.72% |
| [320 INT8](models/vrp-320-int8.onnx) | 97.04% | 68.86% | 93.08% | 96.90% | 94.95% |
| [320 FP32](models/vrp-320-fp32.onnx) | 97.41% | 69.02% | 93.18% | 97.01% | 95.06% |
| [480 INT8](models/vrp-480-int8.onnx) | 97.90% | 70.28% | 96.93% | 97.89% | 97.41% |
| [480 FP32](models/vrp-480-fp32.onnx) | 97.92% | 70.54% | 96.82% | 97.78% | 97.30% |
| [640 INT8](models/vrp-640-int8.onnx) | 98.71% | 70.66% | 94.26% | 98.23% | 96.20% |
| [640 FP32](models/vrp-640-fp32.onnx) | 98.69% | 70.84% | 93.86% | 98.34% | 96.05% |

[Full test results](benchmarks/vrp-test.json) include AP75, size breakdowns and 95% exact binomial intervals. Near-duplicate scenes and multiple plates per photo can make those intervals optimistic. To reproduce the evaluation, install `pycocotools==2.0.11` alongside the runtime requirements and run [`python vrp_eval.py /path/to/test.zip`](vrp_eval.py).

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

The [aggregate LH report](benchmarks/vrp-lh.json) covers single-threaded CPU inference on Linux ARM64 with 0.5 vCPU, 512 MiB and no swap. After four warmups, each export processed the validation photos three times (123 timings). Latency includes decoding, resize, inference and NMS. Disk reads, OCR and queue time are excluded. Extra boxes have no reference match. The cutoff was fixed across sizes for this comparison. The 256 INT8 model had previously been evaluated on this test split at 0.50.

Training logs for [256](training/vrp-256.csv), [320](training/vrp-320.csv), [480](training/vrp-480.csv) and [640](training/vrp-640.csv) report validation metrics before quantization. The runs used AdamW, initial learning rate 0.001, batch size 64, seed 17, mixed precision, and no mosaic or flips. The exported graph is unchanged by the release metadata update.

### CMU models

The remaining benchmarks cover the CMU family, trained on Thailand License Plates v1. These models use VRP only for external evaluation.

| Export | MiB | Conv GFLOPs | Mean / p95 ms | RSS MiB | CMU AP50–95 | VRP AP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| [320 INT8](models/plate-320-int8.onnx) | 3.17 | 2.021 | 44.3 / 86.6 | 96.7 | 79.46% | 33.40% |
| [320 FP32](models/plate-320-fp32.onnx) | 11.55 | 2.021 | 80.5 / 102.6 | 109.3 | 79.61% | 32.78% |
| [256 INT8](models/plate-256-int8.onnx) | 3.15 | 1.293 | 27.4 / 67.6 | 94.2 | 77.43% | 34.84% |
| [256 FP32](models/plate-256-fp32.onnx) | 11.54 | 1.293 | 57.6 / 98.4 | 104.1 | 78.28% | 35.29% |

**For unfamiliar cameras**, compare against YOLOv9-T 384 before deploying. At a shared score cutoff of 0.05 it found 862 of 902 plates on VRP, versus 511 for 320 INT8. The tradeoff was higher CMU pipeline latency (153.6 vs 44.3 ms). The baselines' training overlap with VRP is unknown.

All four CMU exports have **3,005,827 learned parameters** after fusion. [Nominal compute](benchmarks/complexity.json) counts convolution only, at two operations per multiply-accumulate for either precision. The 256 and 320 models use 0.647 and 1.010 GMAC per image respectively. INT8 reduces storage and changes arithmetic precision. It leaves the operation count unchanged.

Times cover ZIP read through filtered boxes on Linux ARM64, 0.5 vCPU and 512 MiB. AP uses 52 CMU validation images and 882 VRP test images. See the [six-model comparison](docs/BENCHMARKS.md) for timing boundaries, negative scenes, baselines and raw results.

![Latency, average precision and memory](docs/comparison.svg)

Weights and code are hosted on [GitHub](https://github.com/imsobluu/thai-plate-detector) and mirrored on [Hugging Face](https://huggingface.co/imsobluu/thai-plate-detector). After installing `huggingface_hub`, you can fetch a single ONNX file directly:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("imsobluu/thai-plate-detector", "models/plate-320-int8.onnx")
```

Hugging Face stores `> 10 MiB` FP32 exports via Git LFS/Xet.

## Quickstart

Requires Python 3.12. Clone from [GitHub](https://github.com/imsobluu/thai-plate-detector) or [Hugging Face](https://huggingface.co/imsobluu/thai-plate-detector):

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

| Flag | Default | Valid values |
|---|---|---|
| `--family` | `cmu` | `cmu`, `vrp` |
| `--size` | `320` | Both families support `256` and `320`. VRP also supports `480` and `640`. |
| `--precision` | `int8` | `int8`, `fp32` |
| `--threshold` | `0.05` | Float in `[0, 1]` (keeps scores strictly `> threshold`) |

Replace `photo.jpg` with a local image. The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with `width`, `height`, and up to three `plates`, each with `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels). Example output schema:

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

From Python, reuse a session across images. Pass an already oriented `PIL.Image`, because `detect()` does not apply EXIF rotation (`max_detections` defaults to `3` and accepts integers from `1` to `100`):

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

The default `0.05` score cutoff is exploratory; validate and tune it on your own imagery before deployment.

## Detection accuracy

### In-domain: CMU Thailand License Plates v1

Each CMU v1 validation and test image is a `640 × 640` square with one labeled plate (`52` validation images, `7` test images, `0` empty scenes). Because both splits are small and plate-only, exact 95% Clopper-Pearson binomial confidence intervals are shown alongside point recall—in particular, `7/7` on the test split corresponds to a 95% CI of `59.04%–100.00%` and provides little evidence by itself about performance on new traffic or empty scenes.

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

**Precision, recall, and F1** use the CLI defaults (score `> 0.05`, top three boxes) and greedy one-to-one matching at IoU `≥ 0.50`. Precision is the share of emitted boxes matching a ground-truth plate; recall is the share of ground-truth plates matched; F1 is their harmonic mean.

**COCO box metrics** rank up to `100` detections per image with `score > 0`, including low-confidence boxes hidden by the CLI cutoff—which is why `mAP@50` can exceed recall at `> 0.05`. With one class, mAP equals plate AP. `mAP@50` and `mAP@75` require IoU `≥ 0.50` and `≥ 0.75`; `mAP@50–95` and `AR@100` average across ten IoU thresholds from `0.50` to `0.95` in steps of `0.05`. Both evaluations use NMS at IoU `0.45`.

Reproduce [benchmarks/accuracy.json](benchmarks/accuracy.json) from the [CMU v1 YOLOv8 ZIP](#evaluation-and-training) with [accuracy.py](accuracy.py). Mac and Linux ARM64 runs (0.5 vCPU, 512 MiB RAM) produced identical scores. Only evaluation requires `pycocotools`:

```sh
python -m pip install pycocotools==2.0.11
python accuracy.py /path/to/cmu.zip
```

### Threshold sweep and uncertainty

The default cutoff `0.05` was selected empirically from the CMU v1 validation sweep recorded in [benchmarks/results.json](benchmarks/results.json) (available for the two INT8 exports; FP32 threshold sweeps were not recorded in that report):

- On CMU v1 validation (`N = 52`), true-positive plate detections occur down to raw scores below `0.20`. Raising the cutoff from `0.05` to `0.20` drops `320 INT8` matches from `51/52` (`98.08%`, 95% CI `89.74%–99.95%`) to `46/52` (`88.46%`, 95% CI `76.56%–95.65%`) with `0` extra boxes, and drops `256 INT8` from `51/52` to `47/52` (`90.38%`, 95% CI `78.97%–96.80%`).
- For `320 INT8`, `0.04` and `0.05` form an empirical plateau achieving `51/52` matched plates with `0` extra boxes (`99.03%` F1). Lowering the cutoff to `0.03` adds `2` extra boxes without recovering the 52nd plate; lowering to `0.025–0.02` recovers `52/52` with `3` extra boxes, and `0.01` emits `22` extra boxes.
- Similarly, `320 FP32` matches `50/52` plates at `score > 0.05` (`96.15%`, 95% CI `86.79%–99.53%`) while retaining `99.93%` `mAP@50`, confirming empirically that its two missed plates are ranked above background with raw scores `≤ 0.05`.
- Because this sweep comes from `52` plate-positive validation images with no empty scenes, `0.05` is an exploratory operating point rather than a calibrated probability threshold. Validate and adjust `--threshold` on target scenes (especially when plate-free frames are expected).

<details>
<summary>View all ten score thresholds and recall intervals</summary>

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

### False positives at the default cutoff

| Export | Background FPPI | Affected / 97 | Masked FPPI | Affected / 59 |
|---|---:|---:|---:|---:|
| 320 INT8 | 0.031 | 3 | 0.017 | 1 |
| 320 FP32 | 0.031 | 3 | 0.051 | 3 |
| 256 INT8 | 0.021 | 2 | 0.085 | 5 |
| 256 FP32 | 0.010 | 1 | 0.119 | 7 |

FPPI means false positive boxes per image. We visually selected 97 COCO128 scenes without visible plates and separately covered the labeled plates in 59 CMU photos. Mask edges can trigger detections. These small samples cannot establish false alarm rates on deployment cameras. See the [protocol and controls](docs/BENCHMARKS.md).

### External evaluation

**CMU test and AU Parking overlap.** All seven CMU test images match AU Parking images by source filename stem and plate box coordinates, even though the pixels differ. No CMU training stem matched AU or VRP. The [overlap audit](benchmarks/audit.json) found no exact pixel duplicates across CMU splits. However, 10 validation photos and two test photos shared timestamp prefixes with training photos. This can indicate related captures or batch uploads. Do not pool these results as independent observations. The recall intervals assume independent trials and may understate uncertainty.

[Full external results](benchmarks/external.json) · [Evaluation and audit instructions](docs/BENCHMARKS.md)

To measure out-of-distribution generalization without retraining, all four CMU ONNX exports (verified against [SHA256SUMS](SHA256SUMS) at commit `a6c28f0`) were evaluated separately on two external CC BY 4.0 test splits on local macOS CPU using the exact same accuracy protocol as [accuracy.py](accuracy.py) (COCO single-class bbox AP/AR with `score > 0` and `maxDets = 100`; precision, recall, and F1 at `score > 0.05`, top 3, greedy IoU `≥ 0.50`; NMS `0.45`).

- **Overlap screen:** Neither external split had exact grayscale pixel matches or `32 × 32` grayscale Pearson correlation `≥ 0.95` against any of the `200` CMU v1 images, and neither contained exact within-split duplicates. Similar scenes within each split were retained (`4` AU and `14` VRP images matched an earlier sample in the same split at correlation `≥ 0.95`). This screen does not rule out common upstream sources or related video frames.

#### 1. Vehicle Registration Plates (`test.zip`, VRP)

Source: [keremberke/license-plate-object-detection (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `test.zip` SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`). `882` images with `902` labeled plates, no empty scenes, country distribution unverified.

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

#### 2. AU Parking v4 (`test` split) — Full test result

Source: [AU Parking v4 (`au-parking-ffplf/license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), evaluated from the verified GitHub mirror [Thai-License-Plate-Dataset (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (`1,632` files verified against the Git tree). Contains `816` images and `840` labels—grayscale stretched squares with adaptive equalization, of which `657` ground-truth boxes span the entire frame. **The table below is the full (`all`) test split result:**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/840) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 11.55% | 9.05% | 7.69% | 8.80% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| 320 FP32 | 11.59% | 9.32% | 7.79% | 8.83% | 67.41% | 10.83% (91/840) | 8.81%–13.13% | 44 | 18.67% |
| 256 INT8 | 11.56% | 9.51% | 7.55% | 8.81% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| 256 FP32 | 11.42% | 9.28% | 7.38% | 8.51% | 59.48% | 10.83% (91/840) | 8.81%–13.13% | 62 | 18.33% |

<details>
<summary>View AU Parking results by plate width and the overlap sensitivity check</summary>

#### AU Parking v4 — Exploratory scale breakdown (separate from full test result)

As a [sensitivity check](benchmarks/sensitivity.json), we excluded the seven CMU matches from the 108 AU photos where the widest plate occupies less than half the image width. For 320 INT8, recall went from 89/131 (67.94%) to 82/124 (66.13%). The tables below keep the original partitions.

Because `657` of `840` AU test labels span the full frame, the AU test set was also sliced exploratorily by widest labeled plate relative to frame width (`under_half`: `< 50%` of frame width; `half_or_more`: `≥ 50%` of frame width). Treat these slices as diagnostic rather than the primary AU test score:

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

*(On `half_or_more`, `256 INT8` and `256 FP32` had non-zero but `< 0.001%` ranked `mAP@50` and `0` true positives above `0.05`.)*

</details>

## Measured performance

We measured all six exports in separate containers on an Apple M2 running Linux ARM64 with one ONNX Runtime thread, 0.5 vCPU, 512 MiB and no swap. Each export ran twice in opposite orders. The mean and p95 pool 118 timed images after warmup. Time excludes model startup, HTTP, queueing and OCR.

| Export | Graph mean ms | Pipeline mean ms | Median ms | p95 ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 320 INT8 | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| 320 FP32 | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| 256 INT8 | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| 256 FP32 | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| YOLOv9-T 256 | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| YOLOv9-T 384 | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

Graph time includes NMS for the [Open Image Models](https://github.com/ankandrew/open-image-models) baselines only. Pipeline time includes decoding, letterboxing, inference and filtering for all models. [Full results and reproduction commands](docs/BENCHMARKS.md) include a separate comparison of all six detectors on VRP.

![CMU and external VRP recall](docs/recall.svg)

At the shared cutoff, both baselines found more plates on VRP. The training overlap of those models with the evaluation datasets is unknown. The 0.05 cutoff was selected using CMU validation data for the local models. Scores across detectors may differ in calibration.

### Interpreting the results

- At the default cutoff, `320 FP32` missed two validation plates while the other three exports missed one each. The two INT8 models missed different validation photos.
- The [validation sweep](benchmarks/results.json) informed the exploratory `0.05` cutoff (see [Threshold sweep and uncertainty](#threshold-sweep-and-uncertainty)).
- All training, calibration, and CMU v1 evaluation images were `640 × 640` squares, so INT8 calibration saw no gray `(114, 114, 114)` letterbox padding. Validate non-square photos, empty scenes, multiple plates, and distant or obscured plates separately.
- Host load varied across container runs: the [two validation passes](benchmarks/precision.json) averaged `34.8` and `60.3 ms` for `320 INT8`, versus `26.2` and `29.2 ms` for `256 INT8`. Earlier [paired INT8 trials](benchmarks/results.json) averaged `39.9` and `30.7 ms` respectively. All timings exclude HTTP, queueing, and OCR.

## Intended uses, limitations, and failure modes

- **Intended use:** Local, CPU-only bounding-box detection of Thai vehicle license plates in full-vehicle photographs (for example, cropping regions for downstream OCR or redaction/blurring pipelines).
- **Out of scope:** Character recognition (OCR), unattended enforcement, ticketing, access control, surveillance tracking, or any consequential decision made without human review and domain validation.
- **Empirically observed failure modes:**
  - *Pre-cropped / full-frame plates (`≥ 50%` of frame width):* All four CMU exports scored `0/709` (`0.00%` recall, 95% CI `0.00%–0.52%`) on the AU `half_or_more` slice while emitting `38–55` false positives. Do not feed tight plate crops into this detector.
  - *Domain and preprocessing shift:* Zero-shot recall dropped to `54.88%–57.98%` on VRP (unverified country mix) and `67.94%–69.47%` on AU `under_half` (grayscale, stretched squares with adaptive equalization).
  - *Small training and negative samples:* Fine-tuned on `141` `640 × 640` CMU v1 images (`142` plates); neither CMU v1, VRP, nor AU includes empty plate-free scenes, and `0.05` is an exploratory cutoff that can emit false positives on background imagery.
  - *Output cap & EXIF boundary:* The CLI caps outputs at `3` detections per image (Python `detect()` accepts `max_detections` up to `100`) and only the CLI applies `ImageOps.exif_transpose`.
- **Privacy and ethics:** Vehicle photographs and license plates can identify individuals and may be regulated as personal data under applicable privacy laws. Inference runs locally without uploading imagery; minimize image retention, apply appropriate access controls, and review consequential decisions manually.

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for the full model card.

## Evaluation and training

Download [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) in YOLOv8 format and keep the ZIP outside the checkout. Run a single local split pass with [benchmark.py](benchmark.py):

```sh
python benchmark.py /path/to/cmu.zip --size 320 --precision fp32 --split valid
python benchmark.py /path/to/cmu.zip --size 256 --precision int8 --split valid
```

Use `benchmark.py` for one split at the default cutoff. The [comparison runner](docs/BENCHMARKS.md) reproduces the pooled timing protocol. Earlier timings in [precision.json](benchmarks/precision.json) came from separate runs. Keep the test split out of threshold selection.

For training, use a separate CUDA environment with PyTorch, the inference dependencies (`requirements.txt`), Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`. Download the [upstream checkpoint (`yolov8n.pt`)](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). [training/train.py](training/train.py) verifies its SHA-256 (`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`) before loading it:

```sh
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256
```

`training/train.py` writes to the fixed directory `runs/<size>` (`exist_ok=False`), so rename an existing `runs/320` or `runs/256` before re-running that size.

It validates exact CMU v1 split counts (`141` train, `52` val) and `640 × 640` `.jpg` inputs (the reference archive SHA-256 is recorded in [benchmarks/results.json](benchmarks/results.json)), disables third-party tracker keys (`wandb`, `mlflow`, `comet`, `hub`, `clearml`, `neptune`, `raytune`, `dvc`) in global Ultralytics `settings`, trains for `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, seed `17`, `patience=5`, `amp=False`, `fliplr=0`, `flipud=0`, `mosaic=0`, `close_mosaic=0`), and exports `best.pt` (epoch `13` in both [training/320.csv](training/320.csv) and [training/256.csv](training/256.csv)).

Outputs are written to `runs/<size>/fit/weights/best.onnx` (opset-17 FP32) and `runs/<size>/detector-int8.onnx` (static MinMax QDQ INT8 calibrated on the `141` training images only, quantizing `63` of `64` `Conv` nodes while excluding `/model.22/dfl/conv/Conv`). `train.py` does not copy files into `models/`, rewrite ONNX `description` metadata, or update [SHA256SUMS](SHA256SUMS). GPU and library differences can change outputs.

Use [the packaging script](training/package.py) to stamp the ONNX description and regenerate digests in a staging directory. We verified all four original exports reproduce the published bytes after changing only that metadata field. [Original and published hashes](benchmarks/packaging.json).

### Rebuilding and verifying the exports

Install [training dependencies](training/requirements.txt) in a separate CUDA environment. The FP32 files identify PyTorch 2.14.1 as the exporter. The [verified environment](benchmarks/environment.json) records known software versions. The original GPU model, CUDA driver and complete environment lock were not recorded. Capture versions for new runs and stage the exports outside the shipped model directory.

```sh
python training/environment.py --mode runtime --output runs/environment.json
python training/complexity.py --check benchmarks/complexity.json
python training/package.py package --runs-dir runs --models-dir runs/staged/models --sha256sums runs/staged/SHA256SUMS --log runs/staged/packaging-log.json
```

The complexity check covers the published models. Run the packaging command after both training jobs have finished. Review the staged digests and rerun evaluation before replacing any published weights.

## License and attribution

- **Code and weights:** Released under [GNU AGPL v3](LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) through fine-tuning, ONNX export, and quantization. See [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training & in-domain evaluation dataset:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygon labels were converted to enclosing rectangles; images and labels are excluded from this repository.
- **External evaluation datasets for CMU**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), evaluated via the verified GitHub mirror [llsrwsaint225/Thai-License-Plate-Dataset (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - Vehicle Registration Plates (`test.zip`), [keremberke/license-plate-object-detection (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Citation

If you use these weights or evaluation scripts, please cite this repository alongside Ultralytics YOLOv8 and the respective CC BY 4.0 datasets:

```bibtex
@misc{imsobluu2026thaiplatedetector,
  author       = {imsobluu},
  title        = {Thai Plate Detector: Lightweight YOLOv8n ONNX Models for CPU License Plate Detection},
  year         = {2026},
  howpublished = {\url{https://github.com/imsobluu/thai-plate-detector}},
  note         = {ONNX weights mirrored at \url{https://huggingface.co/imsobluu/thai-plate-detector}}
}
```

## Working with an agent

Ask your coding agent to read [AGENTS.md](AGENTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md), verify [SHA256SUMS](SHA256SUMS), run `python -m unittest -q`, evaluate all four CMU exports (`256`/`320` × `int8`/`fp32`) before changing preprocessing or weights, and keep `README.md` and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) synchronized.

---

[Model card](docs/MODEL_CARD.md) · [Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md)
