<a id="comparing-the-six-onnx-exports"></a>
# Benchmarks and evaluation protocol

This document is the complete generated reference for accuracy, latency, memory footprint, static compute complexity, threshold sweeps, negative-scene false positives, and dataset overlap audits across all **12 shipped ONNX exports** (derived from **6 fine-tuned YOLOv8n checkpoints** across the CMU and VRP families) and three external baselines: two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) and one portable FP32 ORT conversion of [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) (`640`). Third-party baseline binaries and all dataset archives remain outside this repository.

Every performance table below is generated deterministically by [`../scripts/generate_docs.py`](../scripts/generate_docs.py) from JSON reports under [`../benchmarks/results/`](../benchmarks/results/) and [`../benchmarks/historical/`](../benchmarks/historical/).

## Unified comparison of all 12 shipped exports

![Overview of all twelve ONNX exports on public VRP test accuracy and model footprint](overview.svg)

Shared latency and peak RSS come exclusively from the single-pass 52-image CMU v1 validation container benchmark ([`../benchmarks/results/reference.json`](../benchmarks/results/reference.json), [`REFERENCE.md`](REFERENCE.md)). VRP test accuracy (`882` images, `902` plates; COCO AP at `score > 0`, `maxDets = 100`; P/R/F1 at `score > 0.05`, top `3`, IoU `≥ 0.50`, NMS `0.45`) comes from [`../benchmarks/results/external.json`](../benchmarks/results/external.json) for CMU exports (zero-shot) and [`../benchmarks/results/vrp-test.json`](../benchmarks/results/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`../benchmarks/results/reference.json`](../benchmarks/results/reference.json) (matching [`../benchmarks/results/accuracy.json`](../benchmarks/results/accuracy.json) for CMU exports).

<!-- BEGIN GENERATED: unified-models-docs -->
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
<!-- END GENERATED: unified-models-docs -->

- **Static graph complexity:** All 12 exports share `3,005,827` fused learned parameters (`3,000,432` Conv weights and `5,395` Conv biases across `63` learned `Conv` nodes; excludes the `16`-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Conv-only batch-1 compute (`1 MAC = 2 FLOPs`, decimal `1e9`): `0.647 GMAC / 1.293 GFLOPs` (`256`), `1.010 GMAC / 2.021 GFLOPs` (`320`), `2.273 GMAC / 4.547 GFLOPs` (`480`), and `4.041 GMAC / 8.083 GFLOPs` (`640`). Verified reports: [`../benchmarks/results/complexity.json`](../benchmarks/results/complexity.json) (CMU) and [`../benchmarks/results/vrp-complexity.json`](../benchmarks/results/vrp-complexity.json) (VRP).
- **Split provenance:** CMU validation (`52` images) is in-domain for the CMU family (used for checkpoint selection and threshold analysis) and a transfer evaluation for the VRP family and RT-DETRv2. VRP test (`882` images, `902` plates) is an in-domain held-out test split for the VRP family (excluded from training and calibration) and a zero-shot external split for the CMU family.

## RT-DETRv2 comparison on VRP test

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

### Detection counts by confidence cutoff

<!-- BEGIN GENERATED: vrp-reference-counts -->
| Detector | Score above | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RT-DETRv2 FP32 | 0.05 | 888 | 52 | 14 | 94.47% | 98.45% | 96.42% |
| RT-DETRv2 FP32 | 0.20 | 885 | 20 | 17 | 97.79% | 98.12% | 97.95% |
| `vrp-256-int8` | 0.05 | 867 | 84 | 35 | 91.17% | 96.12% | 93.58% |
| `vrp-256-int8` | 0.20 | 864 | 30 | 38 | 96.64% | 95.79% | 96.21% |
| `vrp-320-int8` | 0.05 | 874 | 65 | 28 | 93.08% | 96.90% | 94.95% |
| `vrp-320-int8` | 0.20 | 871 | 20 | 31 | 97.76% | 96.56% | 97.16% |
| `vrp-480-int8` | 0.05 | 883 | 28 | 19 | 96.93% | 97.89% | 97.41% |
| `vrp-480-int8` | 0.20 | 879 | 18 | 23 | 97.99% | 97.45% | 97.72% |
| `vrp-640-int8` | 0.05 | 886 | 54 | 16 | 94.26% | 98.23% | 96.20% |
| `vrp-640-int8` | 0.20 | 885 | 25 | 17 | 97.25% | 98.12% | 97.68% |
<!-- END GENERATED: vrp-reference-counts -->

Both cutoffs were fixed before scoring. The CLI default is 0.05. The comparison at 0.20 illustrates the effect of filtering lower-confidence detections. No image in this split is plate-free, so these counts cannot estimate the false-positive rate on empty scenes.

The [aggregate report](../benchmarks/results/vrp-reference.json) includes AP by plate size, recall intervals and the archive and model digests. The [external RT-DETRv2 graph](REFERENCE.md#reference-artifact) uses direct bilinear RGB resizing to 640 × 640. Predictions are mapped to the original image dimensions with integer bounds and no NMS. YOLOv8n uses letterboxing and NMS at IoU 0.45.

The Linux ARM64 workers ran ONNX Runtime 1.31.1 with one CPU thread, two warmups per worker and one measured pass. Timing excludes archive reads, initialization, scoring and OCR. Peak RSS is the largest process high-water mark observed for the model. These measurements are separate from the CMU validation run below.

To reproduce the parallel run, use Docker with cgroup v2, the pinned VRP test ZIP, the external portable graph and a new output directory. The input files must be readable by container user 65532. Install the runtime dependencies and `pycocotools==2.0.11` for scoring. Omitting `VRP_WORKERS` uses one RT-DETRv2 worker.

```sh
docker build -f Dockerfile.comparison -t plate-comparison .
VRP_WORKERS=6 sh evaluation/run_vrp_reference.sh /path/to/vrp.zip /path/to/model.ort /path/to/new-output > vrp-reference.json
```

## Shared CMU validation timing with RT-DETRv2

The [RT-DETRv2 reference benchmark](REFERENCE.md) ([`../benchmarks/results/reference.json`](../benchmarks/results/reference.json)) ran all 12 shipped YOLOv8n exports and one portable FP32 ORT conversion of `justjuu/rtdetr-v2-license-plate-detection` (`640 × 640`) in separate Linux aarch64 containers capped at `0.5 vCPU`, `512 MiB` RAM, no swap, and one ONNX Runtime CPU thread (two warmups, one serial pass over `52` CMU validation JPEGs from JPEG decode through top-3 postprocessing; excludes ZIP read, session startup, and COCO scoring).

![Mean and p95 latency by model on a logarithmic axis](reference.svg)

Under that protocol, `RT-DETRv2 FP32` reached `100.00%` AP50, `66.05%` AP50–95, `83.87%` precision, and `100.00%` recall (`52/52`, `10` FP) at `4,157.2 ms` mean (`5,686.1 ms` p95) and `440.5 MiB` peak RSS, compared to `31.2–259.9 ms` (`91.8–148.0 MiB` RSS) across the 12 YOLOv8n exports. See [`REFERENCE.md`](REFERENCE.md) for the full 13-row table, artifact SHA-256 digests, and container reproduction commands.

<a id="external-test-on-vehicle-registration-plates"></a>
## Vehicle Registration Plates v1 (`test.zip`, VRP)

Evaluated on the pinned [VRP test split](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, `882` images, `902` labeled plates, `0` empty scenes; country mix unverified).

### VRP family test accuracy and precision–recall curves (in-domain held-out test)

Measured directly on the eight VRP exports (`score > 0` for COCO AP, `score > 0.05` top `3` for P/R/F1; fixed-cutoff counts match identically across `0` and `0.001` AP floors). Source reports: [`../benchmarks/results/vrp-test.json`](../benchmarks/results/vrp-test.json) and [`../benchmarks/results/vrp-curves.json`](../benchmarks/results/vrp-curves.json).

![VRP precision-recall curves across all eight VRP exports](vrp-pr.svg)

<!-- BEGIN GENERATED: vrp-test-docs -->
| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`vrp-256-int8`](../models/vrp-256-int8.onnx) | 96.35% | 81.31% | 67.95% | 71.86% | 91.17% | 96.12% (867/902) | 94.64%–97.28% | 84 | 93.58% |
| [`vrp-256-fp32`](../models/vrp-256-fp32.onnx) | 96.39% | 82.62% | 68.34% | 72.18% | 91.54% | 96.01% (866/902) | 94.52%–97.19% | 80 | 93.72% |
| [`vrp-320-int8`](../models/vrp-320-int8.onnx) | 97.04% | 80.97% | 68.86% | 72.69% | 93.08% | 96.90% (874/902) | 95.54%–97.93% | 65 | 94.95% |
| [`vrp-320-fp32`](../models/vrp-320-fp32.onnx) | 97.41% | 81.85% | 69.02% | 72.73% | 93.18% | 97.01% (875/902) | 95.67%–98.02% | 64 | 95.06% |
| [`vrp-480-int8`](../models/vrp-480-int8.onnx) | 97.90% | 85.82% | 70.28% | 73.94% | 96.93% | 97.89% (883/902) | 96.73%–98.73% | 28 | 97.41% |
| [`vrp-480-fp32`](../models/vrp-480-fp32.onnx) | 97.92% | 85.78% | 70.54% | 74.29% | 96.82% | 97.78% (882/902) | 96.60%–98.64% | 29 | 97.30% |
| [`vrp-640-int8`](../models/vrp-640-int8.onnx) | 98.71% | 85.13% | 70.66% | 74.66% | 94.26% | 98.23% (886/902) | 97.14%–98.98% | 54 | 96.20% |
| [`vrp-640-fp32`](../models/vrp-640-fp32.onnx) | 98.69% | 85.92% | 70.84% | 74.76% | 93.86% | 98.34% (887/902) | 97.27%–99.07% | 58 | 96.05% |
<!-- END GENERATED: vrp-test-docs -->

Exact two-sided 95% Clopper-Pearson binomial intervals assume independent trials; multi-plate images and retained within-split near-duplicates (`14` earlier-match images at `32 × 32` correlation `≥ 0.95` in [`../benchmarks/results/audit.json`](../benchmarks/results/audit.json)) can make these intervals narrower than true sampling uncertainty.

### CMU family zero-shot evaluation on VRP

Evaluated zero-shot on the same `882`-image VRP test split without retraining or threshold retuning ([`../benchmarks/results/external.json`](../benchmarks/results/external.json), `score > 0` COCO AP floor):

<!-- BEGIN GENERATED: cmu-vrp-zeroshot -->
| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 68.96% | 30.20% | 33.40% | 47.34% | 85.88% | 56.65% (511/902) | 53.35%–59.92% | 84 | 68.27% |
| `plate-320-fp32` | 67.19% | 28.77% | 32.78% | 47.25% | 83.05% | 54.88% (495/902) | 51.56%–58.16% | 101 | 66.09% |
| `plate-256-int8` | 66.62% | 30.97% | 34.84% | 48.27% | 80.47% | 57.54% (519/902) | 54.24%–60.79% | 126 | 67.10% |
| `plate-256-fp32` | 67.15% | 32.69% | 35.29% | 48.40% | 79.85% | 57.98% (523/902) | 54.68%–61.23% | 132 | 67.18% |
<!-- END GENERATED: cmu-vrp-zeroshot -->

### Plate-size stratification on VRP (`AP50–95`)

COCO area buckets in source image pixels (`Small`: `< 1,024 px²`; `Medium`: `1,024–9,215 px²`; `Large`: `≥ 9,216 px²`). CMU v1 contains `0` COCO-small plates across all splits, and all four CMU exports score `< 3%` AP50–95 on VRP small plates (CMU rows from [`../benchmarks/results/external.json`](../benchmarks/results/external.json); VRP rows from [`../benchmarks/results/vrp-test.json`](../benchmarks/results/vrp-test.json)):

<!-- BEGIN GENERATED: vrp-by-size -->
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
<!-- END GENERATED: vrp-by-size -->

## In-domain CMU Thailand License Plates v1

Each CMU v1 validation (`N = 52`) and test (`N = 7`) image is a `640 × 640` square containing one labeled plate and no empty scenes. Source report: [`../benchmarks/results/accuracy.json`](../benchmarks/results/accuracy.json) (macOS and Linux ARM64 runs produced identical scores).

<!-- BEGIN GENERATED: cmu-accuracy -->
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
<!-- END GENERATED: cmu-accuracy -->

### CMU validation threshold sweep (historical)

The default `0.05` cutoff was selected empirically from the CMU validation sweep recorded for `plate-320-int8` and `plate-256-int8` in [`../benchmarks/historical/results.json`](../benchmarks/historical/results.json) (FP32 sweeps were not recorded in that file). True-positive detections occur below `0.20`; for `plate-320-int8`, `0.04–0.05` forms a plateau at `51/52` (`0` FP, `99.03%` F1), while `0.025–0.02` recovers `52/52` with `3` FP and `0.01` emits `22` FP. `plate-320-fp32` retains `99.93%` `mAP@50` while matching `50/52` at `> 0.05`, confirming its two missed plates remain ranked with scores `≤ 0.05`.

<!-- BEGIN GENERATED: cmu-threshold-sweep -->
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
<!-- END GENERATED: cmu-threshold-sweep -->

## External zero-shot evaluation: AU Parking v4 and overlap audit

Source: [AU Parking v4 (`au-parking-ffplf/license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), evaluated from the verified GitHub mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (`1,632` files verified; `816` images and `840` labels—grayscale stretched squares with adaptive equalization, including `657` full-frame boxes). Source reports: [`../benchmarks/results/external.json`](../benchmarks/results/external.json) and [`../benchmarks/results/audit.json`](../benchmarks/results/audit.json).

### Full split result (`all`)

<!-- BEGIN GENERATED: au-full -->
| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/840) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 11.55% | 9.05% | 7.69% | 8.80% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-320-fp32` | 11.59% | 9.32% | 7.79% | 8.83% | 67.41% | 10.83% (91/840) | 8.81%–13.13% | 44 | 18.67% |
| `plate-256-int8` | 11.56% | 9.51% | 7.55% | 8.81% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-256-fp32` | 11.42% | 9.28% | 7.38% | 8.51% | 59.48% | 10.83% (91/840) | 8.81%–13.13% | 62 | 18.33% |
<!-- END GENERATED: au-full -->

### Exploratory scale breakdown (separate from full split)

Diagnostic partitions by widest labeled plate width relative to frame width (retaining the full AU split):

- **Exploratory `under_half` (`108` images, `131` plates; widest labeled plate `< 50%` of frame width):**

<!-- BEGIN GENERATED: au-under-half -->
| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/131) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 75.99% | 55.92% | 49.18% | 56.41% | 96.74% | 67.94% (89/131) | 59.23%–75.82% | 3 | 79.82% |
| `plate-320-fp32` | 76.54% | 57.68% | 49.66% | 56.64% | 97.85% | 69.47% (91/131) | 60.82%–77.21% | 2 | 81.25% |
| `plate-256-int8` | 74.97% | 60.81% | 48.08% | 54.05% | 93.68% | 67.94% (89/131) | 59.23%–75.82% | 6 | 78.76% |
| `plate-256-fp32` | 75.11% | 59.85% | 47.53% | 53.51% | 92.86% | 69.47% (91/131) | 60.82%–77.21% | 7 | 79.48% |
<!-- END GENERATED: au-under-half -->

- **Exploratory `half_or_more` (`708` images, `709` plates, including `657` full-frame boxes; widest plate `≥ 50%` of frame width):**

<!-- BEGIN GENERATED: au-half-or-more -->
| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/709) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 41 | 0.00% |
| `plate-320-fp32` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 42 | 0.00% |
| `plate-256-int8` | 0.00% | 0.00% | 0.00% | 0.45% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 38 | 0.00% |
| `plate-256-fp32` | 0.00% | 0.00% | 0.00% | 0.20% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 55 | 0.00% |
<!-- END GENERATED: au-half-or-more -->

*(On `half_or_more`, `plate-256-int8` and `plate-256-fp32` recorded non-zero but `< 0.001%` ranked `mAP@50` and `0` true positives above `0.05`.)*

### Overlap audit and sensitivity check

[`../benchmarks/results/audit.json`](../benchmarks/results/audit.json) checks file/image digests, Roboflow source stems, downsampled grayscale and edge correlations, perceptual hashes, and 14-digit timestamp prefixes:

- All `7` CMU test stems appear in AU Parking v4 test with matching plate coordinates (`IoU ≥ 0.999`) despite AU grayscale/equalization preprocessing; no CMU train or validation stem matched AU or VRP. **Do not pool CMU and AU test sets as independent observations.**
- Within CMU v1, `0` exact duplicates appeared across splits; a loose perceptual-hash screen (`Hamming ≤ 6`) flagged one train–valid and one train–test pair (neither cleared `≤ 4`), and `10` validation and `2` test photos share 14-digit timestamp prefixes with training photos (possible related captures or batch uploads).
- Neither external split contained exact grayscale matches or `32 × 32` grayscale Pearson correlation `≥ 0.95` against any of the `200` CMU images; within-split similar scenes (`4` AU, `14` VRP) were retained.

Re-evaluating exploratory AU `under_half` without the `7` CMU-matching stems ([`../benchmarks/historical/sensitivity.json`](../benchmarks/historical/sensitivity.json)) leaves `101` photos and `124` plates at `score > 0.05`:

<!-- BEGIN GENERATED: au-sensitivity -->
| Export | Matches | Extra boxes | Recall | AP50–95 |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 82 | 3 | 66.13% | 48.01% |
| `plate-320-fp32` | 84 | 2 | 67.74% | 48.45% |
| `plate-256-int8` | 82 | 6 | 66.13% | 46.67% |
| `plate-256-fp32` | 84 | 7 | 67.74% | 46.31% |
<!-- END GENERATED: au-sensitivity -->

## Historical comparison: CMU exports vs. YOLOv9-T baselines

Separately from the single-pass `reference.json` protocol above, the four CMU exports and two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) were benchmarked in a historical two-pass reversed-order container suite on an Apple M2 running a four-core Colima Linux ARM64 VM (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, spinning off, three training warmups per split; [`../benchmarks/historical/comparison.json`](../benchmarks/historical/comparison.json) and [`../benchmarks/historical/transfer.json`](../benchmarks/historical/transfer.json)). Only the four local CMU exports were fine-tuned on CMU; YOLOv9-T training overlap with CMU and VRP is unknown.

![Mean latency, CMU validation AP and peak memory by export](comparison.svg)

The accuracy columns below use CMU validation (`N = 52`); latency columns pool `118` samples (`52` valid + `7` test × `2` reversed passes, including ZIP read). For this six-model comparison only, COCO AP uses `score > 0.001` (`maxDets = 100`) to match the YOLOv9-T baseline score floor; P/R/F1, negative scenes, and timed passes use `score > 0.05`, top `3`, IoU `≥ 0.50`, NMS `0.45`.

<!-- BEGIN GENERATED: yolov9-comparison -->
| Model | AP50 | AP50–95 | Precision | Recall | Graph mean ms | Pipeline mean ms | Median ms | p95 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 99.93% | 79.46% | 100.00% | 98.08% | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| `plate-320-fp32` | 99.93% | 79.61% | 100.00% | 96.15% | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| `plate-256-int8` | 99.59% | 77.43% | 96.23% | 98.08% | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| `plate-256-fp32` | 99.47% | 78.28% | 96.23% | 98.08% | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| `YOLOv9-T 256` | 100.00% | 59.58% | 85.25% | 100.00% | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| `YOLOv9-T 384` | 100.00% | 60.37% | 85.25% | 100.00% | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |
<!-- END GENERATED: yolov9-comparison -->

**Protocol boundaries and variance:** **Graph** measures `session.run` wall time only (YOLOv9-T embeds NMS inside its ONNX graph whereas YOLOv8n returns raw outputs), so **pipeline** time (ZIP read through NMS; excludes startup, HTTP, queueing, OCR, and scoring) is the comparable metric. Peak RSS is the higher Linux process high-water mark before scoring. Because this protocol pools `118` timings including ZIP reads across two passes, mean and `p95` differ from the single-pass `52`-image timings in [`REFERENCE.md`](REFERENCE.md) (for example, `plate-256-int8` averaged `27.4 ms` here vs. `43.0 ms` in `reference.json`; earlier runs in [`../benchmarks/historical/precision.json`](../benchmarks/historical/precision.json) averaged `34.8` and `60.3 ms` for `plate-320-int8` and `26.2` and `29.2 ms` for `plate-256-int8`, and paired INT8 trials in [`../benchmarks/historical/results.json`](../benchmarks/historical/results.json) averaged `39.9` and `30.7 ms`). Scores also differ in calibration across architectures, so `score > 0.05` does not place models at equal precision or recall.

### Historical six-model VRP transfer comparison (`0.001` AP floor)

![Recall on CMU validation and VRP test](recall.svg)

<!-- BEGIN GENERATED: yolov9-transfer -->
| Model | AP50 | AP50–95 | Precision | Recall | F1 | Matches | Extra boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 68.96% | 33.40% | 85.88% | 56.65% | 68.27% | 511 | 84 |
| `plate-320-fp32` | 67.19% | 32.78% | 83.05% | 54.88% | 66.09% | 495 | 101 |
| `plate-256-int8` | 66.62% | 34.84% | 80.47% | 57.54% | 67.10% | 519 | 126 |
| `plate-256-fp32` | 67.15% | 35.29% | 79.85% | 57.98% | 67.18% | 523 | 132 |
| `YOLOv9-T 256` | 93.93% | 53.45% | 85.25% | 93.57% | 89.22% | 844 | 146 |
| `YOLOv9-T 384` | 96.24% | 56.40% | 90.55% | 95.57% | 92.99% | 862 | 90 |
<!-- END GENERATED: yolov9-transfer -->

<a id="negative-scenes"></a>
## Negative scenes

<!-- BEGIN GENERATED: negative-scenes -->
| Model | Natural FPPI | Natural affected | Masked FPPI | Masked affected |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 0.031 | 3/97 | 0.017 | 1/59 |
| `plate-320-fp32` | 0.031 | 3/97 | 0.051 | 3/59 |
| `plate-256-int8` | 0.021 | 2/97 | 0.085 | 5/59 |
| `plate-256-fp32` | 0.010 | 1/97 | 0.119 | 7/59 |
| `YOLOv9-T 256` | 0.557 | 38/97 | 1.305 | 56/59 |
| `YOLOv9-T 384` | 0.567 | 44/97 | 1.085 | 52/59 |
<!-- END GENERATED: negative-scenes -->

FPPI counts false-positive boxes divided by images at `score > 0.05`; affected images have at least one detection. Negative-scene FPPI has not yet been measured for the eight VRP exports.

- **Natural backgrounds:** `97` [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) scenes visually screened before scoring to exclude visible license plates and ambiguous traffic scenes (index list in [`../evaluation/compare.py`](../evaluation/compare.py)); convenience sample without independent annotation review.
- **Masked vehicles:** `59` CMU validation and test images with each labeled box plus an `8 px` margin masked with RGB `(114, 114, 114)`; artificial mask edges can trigger detections.

Neither control establishes a deployment false-alarm rate; validate on unmodified, independently labeled plate-free frames from target cameras.

## Reproduction

Run from the repository root with Python 3.12, Docker, and [`../requirements.txt`](../requirements.txt), keeping all dataset archives and third-party weights outside the checkout. Save the original polygon-label [CMU v1 YOLOv8 archive](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) as `cmu.zip` (SHA-256 `5fcf850dfdad6b5a8b4564e21aefd9e6a37090f191e13276a9fdedc045baa229`).

```sh
data="$HOME/plate-evaluation"
mkdir -p "$data"

# Download VRP test archive, COCO128, and YOLOv9-T baselines (review upstream terms first)
curl -fLsS https://huggingface.co/datasets/keremberke/license-plate-object-detection/resolve/a51194c739991abb50ac8afe14704aa99a66cf51/data/test.zip -o "$data/vrp.zip"
curl -fLsS https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$data/coco128.zip"
for side in 256 384; do
  curl -fLsS "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-$side-license-plates-end2end.onnx" -o "$data/$side.onnx"
done

# 1. Local VRP test, PR curves, CMU accuracy, and static complexity checks (requires pycocotools==2.0.11, onnx==1.23.2)
python -m evaluation accuracy "$data/cmu.zip" > "$data/accuracy.json"
python -m evaluation vrp-eval "$data/vrp.zip" > "$data/vrp-test.json"
python -m evaluation vrp-curves "$data/vrp.zip" --output "$data/vrp-curves.json"
python training/complexity.py --check benchmarks/results/complexity.json
python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json

# 2. Overlap audit, zero-shot external evaluation, and AU sensitivity (repack AU mirror test/ as au-test.zip)
python -m evaluation audit --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/audit.json"
python -m evaluation external --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/external.json"
python -m evaluation sensitivity "$data/cmu.zip" "$data/au-test.zip" > "$data/sensitivity.json"

# 3. Historical container baselines (YOLOv9-T two-pass CMU and VRP transfer)
docker build -f Dockerfile.comparison -t plate-comparison .
sh evaluation/run_comparison.sh "$data" "$data/passes" > "$data/comparison.json"
sh evaluation/run_transfer.sh "$data" "$data/vrp-passes" > "$data/transfer.json"

# 4. Regenerate SVG figures and synchronized Markdown tables / HF model-index
python -m evaluation plot-comparison
python -m evaluation plot-reference
python -m evaluation plot-vrp
python scripts/generate_docs.py
python scripts/validate_docs.py --require-hf --check-checksums
```

To reproduce the shared 12-export + RT-DETRv2 CMU validation container benchmark (`benchmarks/results/reference.json`, `docs/reference.svg`), follow [`REFERENCE.md`](REFERENCE.md#reproduction). For AU Parking v4, repack `test/images/` and `test/labels/` from [`llsrwsaint225/Thai-License-Plate-Dataset`](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (`zip -r "$data/au-test.zip" test/images test/labels`) and compare content digests in [`../benchmarks/results/audit.json`](../benchmarks/results/audit.json).
