<a id="comparing-the-six-onnx-exports"></a>
# Benchmarks and evaluation protocol

This document summarizes measured accuracy, latency, memory footprint, static compute complexity, negative-scene false positives, and overlap audits across all **twelve exported ONNX artifacts** (derived from **six fine-tuned YOLOv8n checkpoints** across the CMU and VRP families) and three external baselines: two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) and one portable FP32 ORT conversion of [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) (`640`). Third-party baseline weights and all dataset archives remain outside this repository.

## Unified comparison of all 12 shipped exports

![Overview of all twelve ONNX exports on public VRP test accuracy and model footprint](overview.svg)

Shared latency and peak RSS come exclusively from the 52-image CMU v1 validation container benchmark ([`../benchmarks/reference.json`](../benchmarks/reference.json), [shared timing and RT-DETR report](REFERENCE.md)). VRP test accuracy (`882` images, `902` plates; COCO AP at `score > 0`, `maxDets = 100`; P/R/F1 at `score > 0.05`, top `3`, IoU `≥ 0.50`, NMS `0.45`) comes from [`../benchmarks/external.json`](../benchmarks/external.json) for CMU exports (zero-shot) and [`../benchmarks/vrp-test.json`](../benchmarks/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`../benchmarks/reference.json`](../benchmarks/reference.json) (matching [`../benchmarks/accuracy.json`](../benchmarks/accuracy.json) for CMU exports).

| Export | Family | Size (MiB) | Conv GFLOPs | CMU valid AP50 / AP50–95 | VRP test AP50 / AP50–95 | VRP P / R / F1 (`> 0.05`) | Shared CMU-52 mean / p95 (ms) | Shared CMU-52 Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`plate-320-int8`](../models/plate-320-int8.onnx) *(default)* | CMU | 3.17 | 2.021 | 99.93% / 79.46% | 68.96% / 33.40% | 85.88% / 56.65% / 68.27% | 42.8 / 83.4 | 94.7 |
| [`plate-320-fp32`](../models/plate-320-fp32.onnx) | CMU | 11.55 | 2.021 | 99.93% / 79.61% | 67.19% / 32.78% | 83.05% / 54.88% / 66.09% | 82.5 / 100.9 | 107.9 |
| [`plate-256-int8`](../models/plate-256-int8.onnx) | CMU | 3.15 | 1.293 | 99.59% / 77.43% | 66.62% / 34.84% | 80.47% / 57.54% / 67.10% | 43.0 / 96.5 | 91.8 |
| [`plate-256-fp32`](../models/plate-256-fp32.onnx) | CMU | 11.54 | 1.293 | 99.47% / 78.28% | 67.15% / 35.29% | 79.85% / 57.98% / 67.18% | 53.1 / 87.8 | 102.8 |
| [`vrp-256-int8`](../models/vrp-256-int8.onnx) | VRP | 3.15 | 1.293 | 99.89% / 56.45% | 96.35% / 67.95% | 91.17% / 96.12% / 93.58% | 31.2 / 65.0 | 91.9 |
| [`vrp-256-fp32`](../models/vrp-256-fp32.onnx) | VRP | 11.54 | 1.293 | 99.89% / 57.68% | 96.39% / 68.34% | 91.54% / 96.01% / 93.72% | 59.8 / 93.3 | 102.8 |
| [`vrp-320-int8`](../models/vrp-320-int8.onnx) | VRP | 3.17 | 2.021 | 100.00% / 54.66% | 97.04% / 68.86% | 93.08% / 96.90% / 94.95% | 37.2 / 74.5 | 94.6 |
| [`vrp-320-fp32`](../models/vrp-320-fp32.onnx) | VRP | 11.55 | 2.021 | 100.00% / 54.31% | 97.41% / 69.02% | 93.18% / 97.01% / 95.06% | 73.9 / 101.7 | 108.1 |
| [`vrp-480-int8`](../models/vrp-480-int8.onnx) | VRP | 3.22 | 4.547 | 99.31% / 53.76% | 97.90% / 70.28% | 96.93% / 97.89% / 97.41% | 77.8 / 99.1 | 112.8 |
| [`vrp-480-fp32`](../models/vrp-480-fp32.onnx) | VRP | 11.60 | 4.547 | 99.31% / 54.30% | 97.92% / 70.54% | 96.82% / 97.78% / 97.30% | 175.2 / 225.2 | 124.3 |
| [`vrp-640-int8`](../models/vrp-640-int8.onnx) | VRP | 3.29 | 8.083 | 99.21% / 48.95% | 98.71% / 70.66% | 94.26% / 98.23% / 96.20% | 127.9 / 183.2 | 144.0 |
| [`vrp-640-fp32`](../models/vrp-640-fp32.onnx) | VRP | 11.67 | 8.083 | 98.90% / 50.15% | 98.69% / 70.84% | 93.86% / 98.34% / 96.05% | 259.9 / 306.6 | 148.0 |

- **Static graph complexity:** All twelve exports share `3,005,827` fused learned parameters (`3,000,432` Conv weights and `5,395` Conv biases across `63` learned `Conv` nodes; excludes the `16`-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Conv-only compute at batch 1 (`1 MAC = 2 FLOPs`, decimal `1e9`): `0.647 GMAC / 1.293 GFLOPs` (`256`), `1.010 GMAC / 2.021 GFLOPs` (`320`), `2.273 GMAC / 4.547 GFLOPs` (`480`), and `4.041 GMAC / 8.083 GFLOPs` (`640`). Verified reports: [`../benchmarks/complexity.json`](../benchmarks/complexity.json) (CMU) and [`../benchmarks/vrp-complexity.json`](../benchmarks/vrp-complexity.json) (VRP).
- **Split provenance and overlap:** CMU validation (`52` images) is in-domain for the CMU family (used for checkpoint selection and threshold analysis) and a transfer evaluation for the VRP family and RT-DETRv2. VRP test (`882` images, `902` plates) is an in-domain held-out test split for the VRP family (excluded from training and calibration) and a zero-shot external split for the CMU family.

## Shared CMU validation comparison with RT-DETRv2

The [RT-DETRv2 reference benchmark](REFERENCE.md) ([`../benchmarks/reference.json`](../benchmarks/reference.json)) ran all twelve shipped YOLOv8n exports and one portable FP32 ORT conversion of `justjuu/rtdetr-v2-license-plate-detection` (`640 × 640`) in separate Linux aarch64 containers capped at `0.5 vCPU`, `512 MiB` RAM, no swap, and one ONNX Runtime CPU thread. Each container ran two warmups followed by one serial pass over the `52` CMU v1 validation JPEGs (`640 × 640`), measuring wall time from JPEG decode through top-3 postprocessing (excluding ZIP read, session startup, and COCO scoring).

![Mean and p95 latency by model on a logarithmic axis](reference.svg)

Under that shared protocol, `RT-DETRv2 FP32` achieved `100.00%` AP50, `66.05%` AP50–95, `83.87%` precision, and `100.00%` recall (`52/52`, `10` FP) at `4,157.2 ms` mean (`5,686.1 ms` p95) and `440.5 MiB` peak RSS. Across the twelve YOLOv8n exports, mean latency ranged from `31.2 ms` (`vrp-256-int8`, `91.9 MiB` RSS) to `259.9 ms` (`vrp-640-fp32`, `148.0 MiB` RSS). All eight VRP exports reached `100.00%` transfer recall (`52/52`) with `72.22%–82.54%` precision (`11–20` FP) and `48.95%–57.68%` AP50–95, compared to `77.43%–79.61%` AP50–95 for the in-domain CMU exports. See [`docs/REFERENCE.md`](REFERENCE.md) for the complete 13-row table, artifact SHA-256 digests, and reproduction commands.

## Accuracy and resource use

Separately from the single-pass `reference.json` run above, the four CMU exports and the two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) were evaluated in a two-pass reversed-order container comparison on CMU v1 ([`../benchmarks/comparison.json`](../benchmarks/comparison.json)). Only the four local CMU exports were fine-tuned on CMU; the YOLOv9-T baselines' training overlap with CMU is unknown.

![Mean latency, CMU validation AP and peak memory by export](comparison.svg)

The first four metrics below use CMU validation (`N = 52`). Median and p95 refer to full pipeline time across `118` pooled samples (`52` validation + `7` test images × `2` reversed passes).

| Model | AP50 | AP50–95 | Precision | Recall | Graph mean ms | Pipeline mean ms | Median ms | p95 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 99.93% | 79.46% | 100.00% | 98.08% | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| `plate-320-fp32` | 99.93% | 79.61% | 100.00% | 96.15% | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| `plate-256-int8` | 99.59% | 77.43% | 96.23% | 98.08% | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| `plate-256-fp32` | 99.47% | 78.28% | 96.23% | 98.08% | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| `YOLOv9-T 256` | 100.00% | 59.58% | 85.25% | 100.00% | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| `YOLOv9-T 384` | 100.00% | 60.37% | 85.25% | 100.00% | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

**Protocol boundaries:** **Graph** measures `session.run` wall time only; the two YOLOv9-T graphs include embedded NMS while the YOLOv8n graphs return raw predictions, so **pipeline** time is the comparable end-to-end metric (ZIP read, JPEG decode, RGB bilinear letterboxing, normalization, inference, filtering, and NMS; excludes model startup, HTTP, queueing, OCR, and scoring). Peak RSS is the higher Linux process high-water mark recorded after timing and before accuracy scoring. Because this protocol pools `118` timings including ZIP reads across two reversed passes, its timings differ slightly from the single-pass `52`-image decode-to-NMS timings in [`REFERENCE.md`](REFERENCE.md).

The host was an Apple M2 with a four-core Colima Linux ARM64 VM. Each fresh container ran one export at `0.5 vCPU` and `512 MiB` with swap disabled and `onnxruntime==1.31.1` on one CPU thread (spinning disabled). Each pass warmed up on three training images before each split. For this six-model comparison, COCO AP ranks up to `100` detections above `0.001` (the score floor in the YOLOv9-T baseline graphs), whereas [`../benchmarks/accuracy.json`](../benchmarks/accuracy.json) and [`../benchmarks/reference.json`](../benchmarks/reference.json) retain scores above `0`. Precision, recall, F1, negative scenes, and timed inference use up to `3` boxes with `score > 0.05`, IoU match `≥ 0.50`, and NMS `0.45`. Scores differ in calibration across architectures, so a shared `0.05` cutoff does not place models at equal recall or precision.

## External test on Vehicle Registration Plates

Evaluated on the pinned [VRP test split](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, `882` images, `902` labeled plates, `0` empty scenes). Country mix is unverified.

### CMU exports vs. YOLOv9-T baselines (six-model transfer protocol)

Accuracy-only container runs using the same `0.001` COCO AP score floor and `> 0.05` top-3 operating point as `comparison.json` ([`../benchmarks/transfer.json`](../benchmarks/transfer.json)). VRP is strictly zero-shot for the four CMU exports; overlap between VRP and the YOLOv9-T baselines' training data is unknown.

![Recall on CMU validation and VRP test](recall.svg)

| Model | AP50 | AP50–95 | Precision | Recall | F1 | Matches | Extra boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 68.96% | 33.40% | 85.88% | 56.65% | 68.27% | 511 | 84 |
| `plate-320-fp32` | 67.19% | 32.78% | 83.05% | 54.88% | 66.09% | 495 | 101 |
| `plate-256-int8` | 66.62% | 34.84% | 80.47% | 57.54% | 67.10% | 519 | 126 |
| `plate-256-fp32` | 67.15% | 35.29% | 79.85% | 57.98% | 67.18% | 523 | 132 |
| `YOLOv9-T 256` | 93.93% | 53.45% | 85.25% | 93.57% | 89.22% | 844 | 146 |
| `YOLOv9-T 384` | 96.24% | 56.40% | 90.55% | 95.57% | 92.99% | 862 | 90 |

### VRP family test results and precision-recall curves (in-domain held-out test)

Measured directly on the eight VRP-trained ONNX exports via [`../vrp_eval.py`](../vrp_eval.py) (`score > 0` for COCO AP, `score > 0.05` top `3` for P/R/F1; fixed-cutoff counts at `> 0.05` match identically across `0` and `0.001` AP floors). Source reports: [`../benchmarks/vrp-test.json`](../benchmarks/vrp-test.json) and [`../benchmarks/vrp-curves.json`](../benchmarks/vrp-curves.json) (generated by [`../vrp_curves.py`](../vrp_curves.py)).

![VRP precision-recall curves across all eight VRP exports](vrp-pr.svg)

| Export | AP50 | AP75 | AP50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vrp-256-int8` | 96.35% | 81.31% | 67.95% | 71.86% | 91.17% | 96.12% (867/902) | 94.64%–97.28% | 84 | 93.58% |
| `vrp-256-fp32` | 96.39% | 82.62% | 68.34% | 72.18% | 91.54% | 96.01% (866/902) | 94.52%–97.19% | 80 | 93.72% |
| `vrp-320-int8` | 97.04% | 80.97% | 68.86% | 72.69% | 93.08% | 96.90% (874/902) | 95.54%–97.93% | 65 | 94.95% |
| `vrp-320-fp32` | 97.41% | 81.85% | 69.02% | 72.73% | 93.18% | 97.01% (875/902) | 95.67%–98.02% | 64 | 95.06% |
| `vrp-480-int8` | 97.90% | 85.82% | 70.28% | 73.94% | 96.93% | 97.89% (883/902) | 96.73%–98.73% | 28 | 97.41% |
| `vrp-480-fp32` | 97.92% | 85.78% | 70.54% | 74.29% | 96.82% | 97.78% (882/902) | 96.60%–98.64% | 29 | 97.30% |
| `vrp-640-int8` | 98.71% | 85.13% | 70.66% | 74.66% | 94.26% | 98.23% (886/902) | 97.14%–98.98% | 54 | 96.20% |
| `vrp-640-fp32` | 98.69% | 85.92% | 70.84% | 74.76% | 93.86% | 98.34% (887/902) | 97.27%–99.07% | 58 | 96.05% |

#### Plate-size stratification on VRP (`AP50–95`)

COCO area buckets in source image pixels (`Small`: `< 1,024 px²`, `151` plates; `Medium`: `1,024–9,215 px²`, `707` plates; `Large`: `≥ 9,216 px²`, `44` plates). CMU rows are from [`../benchmarks/external.json`](../benchmarks/external.json) (zero-shot); VRP rows are from [`../benchmarks/vrp-test.json`](../benchmarks/vrp-test.json) (in-domain test).

| Export | Evaluation status | Small (`151`) | Medium (`707`) | Large (`44`) |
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

## Negative scenes

| Model | Natural FPPI | Images affected | Masked FPPI | Images affected |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 0.031 | 3/97 | 0.017 | 1/59 |
| `plate-320-fp32` | 0.031 | 3/97 | 0.051 | 3/59 |
| `plate-256-int8` | 0.021 | 2/97 | 0.085 | 5/59 |
| `plate-256-fp32` | 0.010 | 1/97 | 0.119 | 7/59 |
| `YOLOv9-T 256` | 0.557 | 38/97 | 1.305 | 56/59 |
| `YOLOv9-T 384` | 0.567 | 44/97 | 1.085 | 52/59 |

FPPI counts extra boxes divided by images at `score > 0.05`; affected images have at least one detection. Negative-scene FPPI has not yet been measured for the eight VRP exports.

- **Natural backgrounds:** `97` [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) photographs visually screened before scoring to exclude visible license plates and ambiguous traffic scenes (sorted JPEG index list in [`../compare.py`](../compare.py)). This is a small convenience sample without independent annotation review.
- **Masked vehicles:** The `59` CMU validation and test photos with each labeled box plus an `8 px` margin masked using RGB `(114, 114, 114)`. Artificial mask edges and surrounding vehicle context can trigger detections.

Neither control establishes a production false-alarm rate; deployment validation requires unmodified, independently labeled plate-free frames from target cameras.

## Reproduce the comparison

Use Docker, Python 3.12, and [`../requirements.txt`](../requirements.txt) from the checkout root, storing all dataset archives and third-party weights in a directory outside the repository. Save the original polygon-label [CMU v1 YOLOv8 archive](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) as `cmu.zip` (SHA-256 `5fcf850dfdad6b5a8b4564e21aefd9e6a37090f191e13276a9fdedc045baa229`; the normalized training box archive has a different digest). Review upstream terms for each asset before use.

```sh
data="$HOME/plate-evaluation"
mkdir -p "$data"
curl -fLsS https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$data/coco128.zip"
for side in 256 384; do
  curl -fLsS "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-$side-license-plates-end2end.onnx" -o "$data/$side.onnx"
done
docker build -f Dockerfile.comparison -t plate-comparison .
sh run_comparison.sh "$data" "$data/passes" > "$data/report.json"
```

The runner checks the baseline and COCO128 digests and requires a fresh `passes` directory per run. The [`Dockerfile.comparison`](../Dockerfile.comparison) image installs `pycocotools==2.0.11`. Timing varies with hardware and host load. After reviewing a new report, replace `benchmarks/comparison.json` and run `python plot_comparison.py` to regenerate `docs/comparison.svg` and `docs/recall.svg`.

To reproduce the shared 12-export + RT-DETRv2 CMU validation timing and accuracy benchmark (`benchmarks/reference.json`, `docs/reference.svg`), follow [`docs/REFERENCE.md`](REFERENCE.md#reproduction).

To repeat the six-model VRP transfer comparison and the eight-export VRP test accuracy, curve, and static complexity evaluations:

```sh
curl -fLsS https://huggingface.co/datasets/keremberke/license-plate-object-detection/resolve/a51194c739991abb50ac8afe14704aa99a66cf51/data/test.zip -o "$data/vrp.zip"
sh run_transfer.sh "$data" "$data/vrp-passes" > "$data/transfer.json"

python vrp_eval.py "$data/vrp.zip" > "$data/vrp-test.json"
python vrp_curves.py "$data/vrp.zip" --output "$data/vrp-curves.json"
python training/complexity.py --check benchmarks/complexity.json
python training/complexity.py --family vrp --check benchmarks/vrp-complexity.json
```

## Reproduce external accuracy and check for overlap

[`../benchmarks/external.json`](../benchmarks/external.json) uses the same `score > 0` floor as [`../accuracy.py`](../accuracy.py) and [`../vrp_eval.py`](../vrp_eval.py), including for COCO AP by box area, across the four CMU exports. The six-model VRP comparison above uses a `0.001` floor to match the YOLOv9-T baseline graphs; fixed-cutoff counts at `score > 0.05` agree identically between both evaluations.

Using the CMU and VRP archives above, repack only the `test/` directory from the [AU Parking v4 mirror](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) with `test/images/` and `test/labels/` at archive root (for example, `zip -r "$data/au-test.zip" test/images test/labels` from the mirror checkout root). ZIP metadata can change the archive digest; compare content digests in [`../benchmarks/audit.json`](../benchmarks/audit.json).

```sh
python -m pip install pycocotools==2.0.11
python audit.py --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/audit.json"
python external.py --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/external.json"
```

The audit checks file/image digests, source stems, downsampled pixel correlations, contrast-resilient edge correlations, perceptual hashes, and 14-digit timestamp prefixes. No exact CMU train/validation/test repeats were found. A loose perceptual hash screen (`Hamming ≤ 6`) flagged one train–validation pair and one train–test pair; neither cleared the stricter `≤ 4` screen. Ten validation and two test images share timestamp prefixes with training images, which may reflect related captures or simultaneous uploads. All seven CMU test source stems appear in AU Parking v4 with matching bounding-box coordinates; do not combine CMU and AU test sets into a larger independent test sample.

### Excluding the shared images

Each of the seven shared source stems has matching plate coordinates (`IoU ≥ 0.999`) while AU pixels differ due to grayscale/equalization preprocessing. Re-evaluating the exploratory AU `under_half` subset without those seven images ([`../benchmarks/sensitivity.json`](../benchmarks/sensitivity.json)) leaves `101` photos and `124` plates at the unchanged `0.05` cutoff:

| Export | Matches | Extra boxes | Recall | AP50–95 |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 82 | 3 | 66.13% | 48.01% |
| `plate-320-fp32` | 84 | 2 | 67.74% | 48.45% |
| `plate-256-int8` | 82 | 6 | 66.13% | 46.67% |
| `plate-256-fp32` | 84 | 7 | 67.74% | 46.31% |

Run `python sensitivity.py "$data/cmu.zip" "$data/au-test.zip"` to repeat this check.
