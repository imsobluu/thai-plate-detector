# Detector architecture

## Execution and data flow

```mermaid
flowchart LR
  VRP["VRP v1 COCO archives"] --> V1["CUDA training (training/train_vrp.py)"]
  V1 --> V2["VRP FP32 ONNX (256, 320, 480, 640)"]
  V2 --> V3["CPU INT8 QDQ calibration (training/quantize_vrp.py, 160 letterboxed train images)"]
  V3 --> V4["VRP INT8 ONNX"]
  A["CMU v1 labels and 640px JPEGs"] --> B["CUDA training (training/train.py)"]
  B --> C["CMU FP32 ONNX (256, 320)"]
  C --> D["Static INT8 QDQ calibration (141 train images)"]
  D --> E["CMU INT8 ONNX"]
  F["Input image"] --> G["EXIF orient in CLI (pre-oriented in Python)"]
  G --> H["RGB 114 bilinear letterbox"]
  C --> I["ONNX Runtime CPU (1 thread)"]
  E --> I
  V2 --> I
  V4 --> I
  H --> I
  I --> J["Shape check, score filter, NMS, top 3"]
  J --> K["Oriented pixel boxes JSON"]
```

## Module and artifact layout

```mermaid
flowchart LR
  D["detect.py"] --> M["models/*.onnx (12 exports) and SHA256SUMS"]
  E["evaluation/ (python -m evaluation)"] --> D
  P["evaluation/plots/"] --> R["benchmarks/results/*.json and benchmarks/historical/*.json"]
  P --> SVG["docs/*.svg"]
  E -. writes .-> R
  T["tests/ (test_*.py)"] --> D
  T --> E
  T --> TR["training/"]
  TR --> RUNS["runs/ (ignored)"]
  TR -. epoch logs .-> CSV["training/*.csv"]
  G["scripts/generate_docs.py"] --> R
  G --> DOCS["README.md, docs/MODEL_CARD.md, docs/BENCHMARKS.md, docs/REFERENCE.md"]
  V["scripts/validate_docs.py"] --> DOCS
  V --> M
  CI[".github/workflows/ci.yml"] --> T
  CI --> G
  CI --> V
```

- **Standalone inference ([`detect.py`](detect.py)):** Public Python API (`session`, `overlap`, `detect`) and CLI supporting all 12 ONNX exports (`cmu`: `256`, `320`; `vrp`: `256`, `320`, `480`, `640` × `int8`, `fp32`). Depends only on [`requirements.txt`](requirements.txt), [`models/`](models/), and [`SHA256SUMS`](SHA256SUMS).
- **Evaluation and plotting ([`evaluation/`](evaluation/), [`evaluation/plots/`](evaluation/plots/)):** Unified CLI entrypoint (`python -m evaluation`) plus evaluation modules (`accuracy.py`, `audit.py`, `benchmark.py`, `compare.py`, `compare_reference.py`, `external.py`, `sensitivity.py`, `summarize_comparison.py`, `summarize_reference.py`, `transfer.py`, `vrp_curves.py`, `vrp_eval.py`), Docker container runners (`run_reference.sh`, `run_comparison.sh`, `run_transfer.sh`), and SVG figure generators under `evaluation/plots/` (`plot_comparison.py`, `plot_reference.py`, `plot_vrp_charts.py`).
- **Benchmark reports ([`benchmarks/results/`](benchmarks/results/), [`benchmarks/historical/`](benchmarks/historical/)):** Active accuracy, reference timing, static complexity, PR curve, audit, environment, and packaging JSON reports live in `benchmarks/results/`. Historical/superseded CMU baseline and threshold-sweep reports (`comparison.json`, `precision.json`, `results.json`, `sensitivity.json`, `transfer.json`) live in `benchmarks/historical/`.
- **Documentation automation and CI ([`scripts/`](scripts/), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** [`scripts/generate_docs.py`](scripts/generate_docs.py) deterministically generates all Markdown benchmark tables and the 12-export Hugging Face `model-index` YAML frontmatter from committed benchmark JSON reports (with `--check` drift detection). [`scripts/validate_docs.py`](scripts/validate_docs.py) checks internal links, anchors, HF Model Card rules, checksums, and anti-leakage hygiene. GitHub Actions CI runs checksum verification, `tests/`, static complexity checks, docs generation sync, and link/model-card validation.
- **Training, quantization, and packaging ([`training/`](training/)):** Decoupled from runtime inference (`train.py`, `train_vrp.py`, `quantize_vrp.py`, `complexity.py`, `environment.py`, `package.py`, `requirements.txt`, and epoch CSV logs). Unit tests reside under [`tests/`](tests/).

## Inference contract

- **Session loader (`detect.session(size=320, precision="int8", family="cmu")`):** Validates `family` (`cmu`, `vrp`), `size` (`256`, `320` for both; `480`, `640` for `vrp`), and `precision` (`int8`, `fp32`), verifies the ONNX file's SHA-256 against [`SHA256SUMS`](SHA256SUMS) before loading, and creates a deterministic single-threaded `CPUExecutionProvider` session (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, inter/intra `allow_spinning = 0`).
- **EXIF boundary:** The `detect.py` CLI applies `ImageOps.exif_transpose` before inference. The Python function `detect.detect(runtime, image, threshold=0.05, *, max_detections=3)` expects an already oriented `PIL.Image` (evaluation harnesses call `detect()` directly on archive JPEGs without EXIF transposition).
- **Preprocessing:** Resize preserving aspect ratio with bilinear interpolation, center on an RGB `(114, 114, 114)` square canvas at the selected size, convert to contiguous `float32` NCHW `[1, 3, S, S]`, and multiply by `1 / 255` (identical for FP32 and INT8).
- **Postprocessing and guards:** Validate `output0` has exact shape `(1, 5, N)` (`N = 1344`, `2100`, `4725`, `8400` for `S = 256`, `320`, `480`, `640`, i.e., `sum((S // s)**2 for s in (8, 16, 32))`) and contains only finite values; otherwise raise `ValueError`. Channels along axis 1 are `[cx, cy, w, h, score]` in input pixels. Reverse letterbox offset and scale, clip to `[0, width] × [0, height]`, discard zero-area boxes (`x2 <= x1` or `y2 <= y1`), keep boxes with `score > threshold` (`threshold` in `[0, 1]`), apply greedy NMS suppressing overlaps `> 0.45` IoU, and cap at `3` boxes by default (`max_detections` `1..100` in Python).

## Evaluation boundary

- **Shared CMU validation and RT-DETRv2 timing ([`docs/REFERENCE.md`](docs/REFERENCE.md), [`benchmarks/results/reference.json`](benchmarks/results/reference.json)):** Runs all 12 shipped exports and one external portable FP32 ORT RT-DETRv2 (`640`) reference in identical capped containers (`0.5 vCPU`, `512 MiB`, no swap, 1 ORT thread, 2 warmups, 1 pass over `52` CMU validation images from JPEG decode through top-3 postprocessing). This report is the unified latency and peak RSS source across all 12 exports.
- **VRP public accuracy and curves ([`benchmarks/results/vrp-test.json`](benchmarks/results/vrp-test.json), [`benchmarks/results/vrp-curves.json`](benchmarks/results/vrp-curves.json)):** Evaluates all eight VRP exports on the pinned `882`-image VRP test archive (`902` plates), computes IoU `≥ 0.50` precision–recall curves (`docs/vrp-pr.svg`) and overview visuals (`docs/overview.svg`), and verifies exact `0.05` count agreement.
- **In-domain CMU accuracy ([`benchmarks/results/accuracy.json`](benchmarks/results/accuracy.json)):** Reuses `detect.session()` and `detect.detect(..., threshold=0.0, max_detections=100)` so COCO AP/AR and CLI fixed-cutoff P/R/F1 (`score > 0.05`, top `3`, greedy IoU `≥ 0.50`, NMS `0.45`) share the exact inference and NMS path, keeping `pycocotools==2.0.11` isolated from inference dependencies.
- **External zero-shot audits ([`benchmarks/results/external.json`](benchmarks/results/external.json), [`benchmarks/results/audit.json`](benchmarks/results/audit.json), [`benchmarks/historical/sensitivity.json`](benchmarks/historical/sensitivity.json)):** Evaluates the four CMU exports zero-shot on VRP and AU Parking v4 with archives outside the checkout, keeping full-split AU results separate from exploratory width partitions (`under_half`, `half_or_more`) and overlap sensitivity exclusions.
- **Historical CMU baselines ([`benchmarks/historical/comparison.json`](benchmarks/historical/comparison.json), [`benchmarks/historical/transfer.json`](benchmarks/historical/transfer.json), [`benchmarks/historical/precision.json`](benchmarks/historical/precision.json), [`benchmarks/historical/results.json`](benchmarks/historical/results.json)):** Preserves two-pass capped Docker comparisons against Open Image Models YOLOv9-T (`256`, `384`), negative-scene FPPI controls (`97` COCO128 + `59` masked CMU), and earlier CMU cutoff sweeps and latency runs.

## Training, quantization, and storage

- **CMU training and quantization ([`training/train.py`](training/train.py), [`training/package.py`](training/package.py)):** Verifies pretrained `yolov8n.pt` SHA-256 (`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`), enforces exact CMU v1 split counts (`141` train, `52` valid `640 × 640` `.jpg`), excludes `test`, writes into `runs/<size>` (`exist_ok=False`), exports opset-17 FP32 ONNX, and calibrates static MinMax QDQ INT8 (`QInt8` activations, per-channel symmetric `QInt8` weights on `63/64` `Conv` nodes, `/model.22/dfl/conv/Conv` FP32) on the `141` training images. [`benchmarks/results/packaging.json`](benchmarks/results/packaging.json) verifies byte-identical reproduction of all four CMU exports after stamping only the ONNX `description` field.
- **VRP training and quantization ([`training/train_vrp.py`](training/train_vrp.py), [`training/quantize_vrp.py`](training/quantize_vrp.py)):** `train_vrp.py prepare --work-dir runs/vrp` builds deduplicated splits (`1,765` valid, `6,176` train; `test` excluded) under `runs/vrp/vrp`; `train_vrp.py train --work-dir runs/vrp` exports raw FP32 ONNX files to `runs/vrp/outputs`; `quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS` calibrates static MinMax QDQ INT8 on `160` deterministically sampled (`seed=17`) letterboxed training images and stamps the ONNX `description` field. [`benchmarks/results/vrp-packaging.json`](benchmarks/results/vrp-packaging.json) records source, graph, and packaged SHA-256 provenance.
- **Static complexity verification ([`training/complexity.py`](training/complexity.py)):** Runs strict `onnx.shape_inference` on all 12 ONNX graphs to verify `3,005,827` fused learned parameters and exact Conv-only MACs/FLOPs against [`benchmarks/results/complexity.json`](benchmarks/results/complexity.json) and [`benchmarks/results/vrp-complexity.json`](benchmarks/results/vrp-complexity.json).
- **Storage, trust, and dual-host parity:** `detect.session()` verifies local digests in [`SHA256SUMS`](SHA256SUMS) before loading. `.gitattributes` keeps `*.onnx` as regular Git binary blobs for GitHub, whereas Hugging Face mirrors store all six FP32 exports (`> 10 MiB`) via Git LFS/Xet. [`README.md`](README.md) (GitHub, no YAML frontmatter, relative links) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) (Hugging Face root `README.md`, generated YAML frontmatter with 12-export `model-index`, direct HF download URLs, zero relative file paths) are kept synchronized by [`scripts/generate_docs.py`](scripts/generate_docs.py) and checked by [`scripts/validate_docs.py`](scripts/validate_docs.py).
