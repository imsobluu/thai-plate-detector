# Detector architecture

## Execution and data flow

```mermaid
flowchart LR
  A["CMU v1 labels and 640px JPEGs"] --> B["CUDA training (train.py)"]
  B --> C["FP32 ONNX (best.onnx)"]
  C --> D["Static INT8 QDQ calibration (train split only)"]
  D --> E["INT8 ONNX (detector-int8.onnx)"]
  F["Input image"] --> G["EXIF orient in CLI (pre-oriented in Python)"]
  G --> H["RGB 114 bilinear letterbox"]
  C --> I["ONNX Runtime CPU (1 thread)"]
  E --> I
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
  T["test_detect.py"] --> B
  B --> C["models/*.onnx and SHA256SUMS"]
  D["training/train.py"] --> E["runs/256 and runs/320 (ignored)"]
  D -. metrics .-> F["training/256.csv and 320.csv"]
  G["benchmarks/*.json"] -. verifies .-> C
```

## Inference contract

- **Session loader (`detect.session(size=320, precision="int8")`):** Validates `size` (`256`, `320`) and `precision` (`int8`, `fp32`), checks the ONNX file's SHA-256 against [SHA256SUMS](SHA256SUMS) before loading, and creates a deterministic single-threaded `CPUExecutionProvider` session (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, inter/intra `allow_spinning = 0`).
- **EXIF boundary:** The `detect.py` CLI applies `ImageOps.exif_transpose` before inference. The Python function `detect.detect(runtime, image, threshold=0.05, *, max_detections=3)` expects an already oriented `PIL.Image` (and `benchmark.py` calls `detect()` directly on archive JPEGs without EXIF transposition).
- **Preprocessing:** Resize preserving aspect ratio with bilinear interpolation, center on an RGB `(114, 114, 114)` square canvas (`256` or `320`), convert to contiguous `float32` NCHW `[1, 3, S, S]`, and multiply by `1 / 255` (for both FP32 and INT8 exports).
- **Postprocessing & guards:** Validate `output0` has exact shape `(1, 5, N)` (`N = 2100` at `320`, `1344` at `256`, i.e., `sum((S // s)**2 for s in (8, 16, 32))`) and contains only finite values; otherwise raise `ValueError`. Channels along axis 1 are `[cx, cy, w, h, score]` in input pixels. Reverse letterbox offset and scale, clip to `[0, width] × [0, height]`, discard zero-area boxes (`x2 <= x1` or `y2 <= y1`), keep boxes with `score > threshold` (for `threshold` in `[0, 1]`), apply greedy NMS suppressing overlaps `> 0.45` IoU, and stop after 3 boxes by default.

[Accuracy evaluation](benchmarks/accuracy.json) uses the same postprocessing with a limit of 100 and a zero score threshold for COCO AP and AR. The first three results above 0.05 reproduce the CLI operating point for precision, recall and F1. The Python API accepts limits from 1 to 100.

## Training, quantization, and storage

- **Training & quantization ([training/train.py](training/train.py)):** Verifies the pretrained `yolov8n.pt` SHA-256 before loading, enforces exact CMU v1 split counts (`141` train, `52` val) and `640 × 640` `.jpg` images, writes numbered files into `runs/<size>` (`exist_ok=False`), excludes the `test` split, and exports `best.pt` to opset-17 FP32 ONNX (`runs/<size>/fit/weights/best.onnx`). Static MinMax QDQ quantization (`QuantFormat.QDQ`, `WeightSymmetric=True`) calibrates on the 141 training images only, quantizing activations (`QInt8`) and per-channel weights (`QInt8`) across 63 of 64 `Conv` nodes while leaving `/model.22/dfl/conv/Conv` in FP32 (`runs/<size>/detector-int8.onnx`). The calibration `Reader` resizes directly to `(side, side)` without letterboxing, which relies on `prepare()` enforcing `640 × 640` square inputs.
- **Storage & trust:** `detect.session()` verifies local digests in [SHA256SUMS](SHA256SUMS) to detect file corruption; obtain the manifest from a trusted revision and train only on trusted local archives. `.gitattributes` stores `*.onnx` as binary Git blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for files >10 MiB (`models/plate-*-fp32.onnx`) and mirroring of linked docs and reports.
- **Packaging metadata & benchmark reports:** All four distributed ONNX exports in `models/` carry rewritten ONNX `description` metadata (`Thai plate detector | YOLOv8n {256,320} {FP32,INT8} | CMU Thailand License Plates v1`), which `training/train.py` does not write. See [benchmarks/precision.json](benchmarks/precision.json) for the four-export comparison (all four `SHA256SUMS` digests) and [benchmarks/results.json](benchmarks/results.json) for earlier INT8 single/paired trials, validation cutoff sweeps, and pre-packaging `original_sha256` digests (recorded for the two INT8 exports only; pre-packaging FP32 digests are not logged in either report).
