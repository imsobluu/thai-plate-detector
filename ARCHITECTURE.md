# Detector architecture

## Execution and data flow

```mermaid
flowchart LR
  VRP["Vehicle Registration Plates v1"] --> V["YOLOv8n at 256, 320, 480 and 640"]
  V --> V2["VRP FP32 and INT8 ONNX"]
  A["CMU v1 labels and 640px JPEGs"] --> B["CUDA training (train.py)"]
  B --> C["FP32 ONNX (best.onnx)"]
  C --> D["Static INT8 QDQ calibration (train split only)"]
  D --> E["INT8 ONNX (detector-int8.onnx)"]
  F["Input image"] --> G["EXIF orient in CLI (pre-oriented in Python)"]
  G --> H["RGB 114 bilinear letterbox"]
  C --> I["ONNX Runtime CPU (1 thread)"]
  E --> I
  V2 --> I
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
  P["compare.py"] --> Y
  V["transfer.py"] --> P
  T["test_detect.py"] --> B
  B --> C["models/*.onnx and SHA256SUMS"]
  D["training/train.py"] --> E["runs/256 and runs/320 (ignored)"]
  D -. metrics .-> F["training/256.csv and 320.csv"]
  G["benchmarks/*.json"] -. verifies .-> C
  M["README.md and docs/MODEL_CARD.md"] -. documents .-> C
  M -. summarizes .-> G
```

[Comparison protocol](docs/BENCHMARKS.md) covers the capped Docker runs. `compare.py` and `transfer.py` share the detection adapters. `summarize_comparison.py` pools timing pairs and `plot_comparison.py` renders the two SVGs from the published JSON. Keep all dataset archives and baseline weights outside the repository.

[Training tools](training/) include `complexity.py` for graph analysis, `environment.py` for version capture and `package.py` for metadata and SHA-256 verification. These tools stay separate from runtime inference.

## Inference contract

- **Session loader (`detect.session(size=320, precision="int8", family="cmu")`):** Validates `size` (CMU and VRP support `256` and `320`, VRP also supports `480` and `640`) and `precision` (`int8`, `fp32`), checks the ONNX file's SHA-256 against [SHA256SUMS](SHA256SUMS) before loading, and creates a deterministic single-threaded `CPUExecutionProvider` session (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, inter/intra `allow_spinning = 0`).
- **EXIF boundary:** The `detect.py` CLI applies `ImageOps.exif_transpose` before inference. The Python function `detect.detect(runtime, image, threshold=0.05, *, max_detections=3)` expects an already oriented `PIL.Image` (and `benchmark.py` and `accuracy.py` call `detect()` directly on archive JPEGs without EXIF transposition).
- **Preprocessing:** Resize preserving aspect ratio with bilinear interpolation, center on an RGB `(114, 114, 114)` square canvas at the selected size, convert to contiguous `float32` NCHW `[1, 3, S, S]`, and multiply by `1 / 255` (for both FP32 and INT8 exports).
- **Postprocessing & guards:** Validate `output0` has exact shape `(1, 5, N)` (`N = 2100` at `320`, `1344` at `256`, i.e., `sum((S // s)**2 for s in (8, 16, 32))`) and contains only finite values; otherwise raise `ValueError`. Channels along axis 1 are `[cx, cy, w, h, score]` in input pixels. Reverse letterbox offset and scale, clip to `[0, width] × [0, height]`, discard zero-area boxes (`x2 <= x1` or `y2 <= y1`), keep boxes with `score > threshold` (for `threshold` in `[0, 1]`), apply greedy NMS suppressing overlaps `> 0.45` IoU, and stop after `3` boxes by default (`max_detections` accepts integers `1..100` in Python).

## Evaluation boundary

[VRP evaluation](vrp_eval.py) reuses the COCO reader and metric functions in [external.py](external.py). The [VRP test report](benchmarks/vrp-test.json) measures the eight VRP files. The [LH report](benchmarks/vrp-lh.json) contains only aggregate reference agreement and timing. See [VRP models](README.md#vrp-models) for calibration and training. The existing training, packaging and complexity tools target CMU.

- **In-domain accuracy ([accuracy.py](accuracy.py), [benchmarks/accuracy.json](benchmarks/accuracy.json)):** Reuses `detect.session()` and `detect.detect(..., threshold=0.0, max_detections=100)` so COCO AP/AR and CLI fixed-cutoff precision/recall/F1 (`score > 0.05`, top 3, greedy IoU `≥ 0.50`, NMS `0.45`) share the exact same inference and NMS path. Keeps `pycocotools==2.0.11` isolated from inference dependencies.
- **Latency and resource benchmarking ([benchmark.py](benchmark.py), [benchmarks/precision.json](benchmarks/precision.json), [benchmarks/results.json](benchmarks/results.json)):** `benchmark.py` executes single-split passes at the hardcoded `0.05` cutoff. Pooled multi-pass container latency, peak RSS, and threshold sweeps are captured in committed JSON reports under `benchmarks/`.
- **External out-of-distribution evaluations:** Zero-shot external evaluations (Vehicle Registration Plates and AU Parking v4) run against the same `detect.session()`, `detect.detect()`, and `accuracy.metrics()` entrypoints with external dataset archives kept outside the checkout. Full dataset results are always reported separately from exploratory slices (such as AU `under_half` vs. `half_or_more`).

## Training, quantization, and storage

- **Training & quantization ([training/train.py](training/train.py)):** Verifies the pretrained `yolov8n.pt` SHA-256 (`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`) before loading, enforces exact CMU v1 split counts (`141` train, `52` val) and `640 × 640` `.jpg` images, writes numbered files into `runs/<size>` (`exist_ok=False`), excludes the `test` split, and exports `best.pt` to opset-17 FP32 ONNX (`runs/<size>/fit/weights/best.onnx`). Static MinMax QDQ quantization (`QuantFormat.QDQ`, `WeightSymmetric=True`) calibrates on the `141` training images only, quantizing activations (`QInt8`) and per-channel weights (`QInt8`) across `63` of `64` `Conv` nodes while leaving `/model.22/dfl/conv/Conv` in FP32 (`runs/<size>/detector-int8.onnx`). The calibration `Reader` resizes directly to `(side, side)` without letterboxing, which relies on `prepare()` enforcing `640 × 640` square inputs.
- **Storage & trust:** `detect.session()` verifies local digests in [SHA256SUMS](SHA256SUMS) to detect file corruption; obtain the manifest from a trusted revision and train only on trusted local archives.
- **Dual-host distribution & documentation parity:**
  - `.gitattributes` stores `*.onnx` as binary Git blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for files `> 10 MiB` (`models/plate-*-fp32.onnx`).
  - [README.md](README.md) is the developer-focused GitHub launchpad (no YAML frontmatter, relative repository links).
  - [docs/MODEL_CARD.md](docs/MODEL_CARD.md) is the Hugging Face model card (uploaded as Hugging Face's root `README.md`) with compliant HF YAML frontmatter (`onnx` tag) and absolute GitHub repository URLs so every file link resolves identically on both GitHub and Hugging Face Hub.
The [packaging report](benchmarks/packaging.json) verifies the original and distributed digests of all four CMU exports. Changing only the description field reproduces each shipped file byte for byte.
