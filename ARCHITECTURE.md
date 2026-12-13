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
  A["benchmark.py"] --> B["detect.py"]
  X["test_accuracy.py"] --> Y["accuracy.py"]
  Y --> A
  Y --> B
  R["external.py"] --> Y
  R --> U["audit.py"]
  U --> A
  S["sensitivity.py"] --> R
  VE["vrp_eval.py"] --> R
  VE --> B
  VC["vrp_curves.py"] --> B
  VC --> U
  VC --> R
  P["compare.py"] --> Y
  V["transfer.py"] --> P
  CR["compare_reference.py"] --> B
  CR --> R
  T["test_detect.py"] --> B
  B --> C["models/*.onnx (12 exports) and SHA256SUMS"]
  D["training/train.py"] --> E["runs/256 and runs/320 (ignored)"]
  D -. metrics .-> F["training/256.csv and 320.csv"]
  DV["training/train_vrp.py"] --> EV["runs/vrp (ignored)"]
  DV -. metrics .-> FV["training/vrp-{256,320,480,640}.csv"]
  QV["training/quantize_vrp.py"] --> EV
  G["benchmarks/*.json"] -. verifies .-> C
  M["README.md, docs/MODEL_CARD.md, docs/BENCHMARKS.md, docs/REFERENCE.md"] -. documents .-> C
  M -. summarizes .-> G
```

- **Shared timing and baseline harnesses:** [`docs/REFERENCE.md`](docs/REFERENCE.md) covers the shared 52-image CMU validation container benchmark across all 12 shipped exports and one RT-DETRv2 FP32 reference (`compare_reference.py`, `run_reference.sh`, `summarize_reference.py`, `plot_reference.py`, `test_reference.py`, `benchmarks/reference.json`, `docs/reference.svg`). [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) covers the two-pass CMU comparison and VRP transfer runs against the two Open Image Models YOLOv9-T baselines (`compare.py`, `transfer.py`, `summarize_comparison.py`, `plot_comparison.py`, `test_compare.py`, `benchmarks/comparison.json`, `benchmarks/transfer.json`, `docs/comparison.svg`, `docs/recall.svg`). Keep all dataset archives and third-party baseline weights outside the repository.
- **Training, quantization, and packaging tools:** [`training/`](training/) stays decoupled from runtime inference (`detect.py`, `requirements.txt`) and includes `train.py` (CMU fine-tuning and INT8 calibration), `train_vrp.py` (VRP split preparation, CUDA fine-tuning, and FP32 ONNX export), `quantize_vrp.py` (CPU static INT8 QDQ quantization, metadata stamping, and provenance verification against `benchmarks/vrp-packaging.json`), `complexity.py` (exact static parameter and Conv MAC/FLOP analysis for both `benchmarks/complexity.json` and `benchmarks/vrp-complexity.json`), `environment.py` (version capture), and `package.py` (CMU metadata stamping and `benchmarks/packaging.json` verification). Unit tests cover runtime and artifacts across `test_detect.py`, `test_accuracy.py`, `test_compare.py`, `test_complexity.py`, `test_external.py`, `test_reference.py`, `test_reports.py`, and `test_vrp_training.py`.

## Inference contract

- **Session loader (`detect.session(size=320, precision="int8", family="cmu")`):** Validates `family` (`cmu`, `vrp`), `size` (`256` and `320` for both families; `480` and `640` for `vrp`), and `precision` (`int8`, `fp32`), verifies the ONNX file's SHA-256 against [`SHA256SUMS`](SHA256SUMS) before loading, and creates a deterministic single-threaded `CPUExecutionProvider` session (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, inter/intra `allow_spinning = 0`).
- **EXIF boundary:** The `detect.py` CLI applies `ImageOps.exif_transpose` before inference. The Python function `detect.detect(runtime, image, threshold=0.05, *, max_detections=3)` expects an already oriented `PIL.Image` (`benchmark.py`, `accuracy.py`, `external.py`, `vrp_eval.py`, and `compare_reference.py` call `detect()` directly on archive JPEGs without EXIF transposition).
- **Preprocessing:** Resize preserving aspect ratio with bilinear interpolation, center on an RGB `(114, 114, 114)` square canvas at the selected size, convert to contiguous `float32` NCHW `[1, 3, S, S]`, and multiply by `1 / 255` (identical for both FP32 and INT8 exports).
- **Postprocessing and guards:** Validate `output0` has exact shape `(1, 5, N)` (`N = 1344` at `256`, `2100` at `320`, `4725` at `480`, `8400` at `640`, i.e., `sum((S // s)**2 for s in (8, 16, 32))`) and contains only finite values; otherwise raise `ValueError`. Channels along axis 1 are `[cx, cy, w, h, score]` in input pixels. Reverse letterbox offset and scale, clip to `[0, width] × [0, height]`, discard zero-area boxes (`x2 <= x1` or `y2 <= y1`), keep boxes with `score > threshold` (for `threshold` in `[0, 1]`), apply greedy NMS suppressing overlaps `> 0.45` IoU, and stop after `3` boxes by default (`max_detections` accepts integers `1..100` in Python).

## Evaluation boundary

- **Shared CMU validation and RT-DETRv2 timing ([`compare_reference.py`](compare_reference.py), [`benchmarks/reference.json`](benchmarks/reference.json), [`docs/REFERENCE.md`](docs/REFERENCE.md)):** Runs all 12 shipped exports and one external portable FP32 ORT RT-DETRv2 (`640`) reference in identical capped containers (`0.5 vCPU`, `512 MiB`, no swap, 1 ORT thread, 2 warmups, 1 pass over `52` CMU validation images from JPEG decode through top-3 postprocessing). This report is the unified latency and peak RSS reference across all 12 shipped exports.
- **VRP public accuracy and curves ([`vrp_eval.py`](vrp_eval.py), [`vrp_curves.py`](vrp_curves.py), [`benchmarks/vrp-test.json`](benchmarks/vrp-test.json), [`benchmarks/vrp-curves.json`](benchmarks/vrp-curves.json)):** `vrp_eval.py` reuses the COCO reader and metric functions in `external.py` to evaluate all eight VRP exports on the pinned `882`-image VRP test archive (`902` plates). `vrp_curves.py` computes IoU `≥ 0.50` precision–recall curves and descriptive multi-cutoff sweeps (`docs/vrp-pr.svg`) while verifying exact agreement with `vrp-test.json` at `0.05`. Overview visuals (`docs/overview.svg`) summarize public accuracy and model footprint.
- **In-domain CMU accuracy ([`accuracy.py`](accuracy.py), [`benchmarks/accuracy.json`](benchmarks/accuracy.json)):** Reuses `detect.session()` and `detect.detect(..., threshold=0.0, max_detections=100)` so COCO AP/AR and CLI fixed-cutoff precision/recall/F1 (`score > 0.05`, top `3`, greedy IoU `≥ 0.50`, NMS `0.45`) share the exact inference and NMS path. Keeps `pycocotools==2.0.11` isolated from inference dependencies.
- **CMU latency and YOLOv9-T baselines ([`benchmark.py`](benchmark.py), [`compare.py`](compare.py), [`transfer.py`](transfer.py), [`benchmarks/comparison.json`](benchmarks/comparison.json), [`benchmarks/transfer.json`](benchmarks/transfer.json), [`benchmarks/precision.json`](benchmarks/precision.json), [`benchmarks/results.json`](benchmarks/results.json)):** `benchmark.py` runs single-split passes at `0.05`; `compare.py` and `transfer.py` evaluate the four CMU exports alongside YOLOv9-T (`256`, `384`) on CMU (two reversed passes, `118` timings including ZIP read), negative controls (`97` COCO128 + `59` masked CMU), and VRP test (`0.001` COCO AP floor).
- **External zero-shot audits ([`external.py`](external.py), [`audit.py`](audit.py), [`sensitivity.py`](sensitivity.py), [`benchmarks/external.json`](benchmarks/external.json), [`benchmarks/audit.json`](benchmarks/audit.json), [`benchmarks/sensitivity.json`](benchmarks/sensitivity.json)):** Evaluates the four CMU exports zero-shot on VRP and AU Parking v4 with external archives outside the checkout, keeping full-split AU results separate from exploratory width partitions (`under_half`, `half_or_more`) and overlap sensitivity exclusions.

## Training, quantization, and storage

- **CMU training and quantization ([`training/train.py`](training/train.py), [`training/package.py`](training/package.py)):** Verifies pretrained `yolov8n.pt` SHA-256 (`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`), enforces exact CMU v1 split counts (`141` train, `52` valid `640 × 640` `.jpg`), writes into `runs/<size>` (`exist_ok=False`), excludes `test`, exports opset-17 FP32 ONNX (`runs/<size>/fit/weights/best.onnx`), and runs static MinMax QDQ INT8 quantization (`QuantFormat.QDQ`, `WeightSymmetric=True`, `QInt8` activations/per-channel weights across `63/64` `Conv` nodes, `/model.22/dfl/conv/Conv` kept FP32) calibrated on the `141` square training images. [`benchmarks/packaging.json`](benchmarks/packaging.json) verifies byte-identical reproduction of all four CMU exports after stamping only the ONNX `description` field.
- **VRP training and quantization ([`training/train_vrp.py`](training/train_vrp.py), [`training/quantize_vrp.py`](training/quantize_vrp.py)):** `train_vrp.py prepare --work-dir runs/vrp` prepares deduplicated splits (`valid` before `train`: `1,765` valid, `6,176` train; `test` excluded) under `runs/vrp/vrp`, and `train_vrp.py train --work-dir runs/vrp` fine-tunes `yolov8n.pt` at `256`, `320`, `480`, and `640` and writes raw FP32 ONNX exports to `runs/vrp/outputs`. `quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS` calibrates static MinMax QDQ INT8 (`63/64` `Conv` nodes, `/model.22/dfl/conv/Conv` FP32) on `160` deterministically sampled (`seed=17`) letterboxed training images and stamps the ONNX `description` field without altering graph bytes. [`benchmarks/vrp-packaging.json`](benchmarks/vrp-packaging.json) stores source, graph, and packaged SHA-256 provenance for original VRP exports (`--verify-vrp-packaging`).
- **Static complexity verification ([`training/complexity.py`](training/complexity.py)):** Analyzes all 12 ONNX graphs (`onnx.shape_inference` strict mode) to verify `3,005,827` fused learned parameters and exact Conv-only MACs/FLOPs against [`benchmarks/complexity.json`](benchmarks/complexity.json) (CMU) and [`benchmarks/vrp-complexity.json`](benchmarks/vrp-complexity.json) (VRP).
- **Storage and trust:** `detect.session()` verifies local digests in [`SHA256SUMS`](SHA256SUMS) to detect corruption across all 12 exports; obtain the manifest from a trusted revision and train only on trusted local archives.
- **Dual-host distribution and documentation parity:**
  - `.gitattributes` stores `*.onnx` as regular Git binary blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for all files `> 10 MiB`, covering all six FP32 exports (`models/*-fp32.onnx`).
  - [`README.md`](README.md) is the GitHub technical repository overview (no YAML frontmatter, relative repository links).
  - [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) is the Hugging Face model card (uploaded verbatim as Hugging Face root `README.md`), with validated HF YAML frontmatter (`onnx` tag and structured `model-index` evaluation entries for all 12 exports), direct Hugging Face download URLs (`https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/...`), and absolute GitHub/raw URLs with zero relative file paths.
