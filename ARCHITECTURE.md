# Detector architecture

```mermaid
flowchart LR
  A["YOLO labels and JPEGs"] --> B["CUDA training"]
  B --> C["FP32 ONNX"]
  C --> D["INT8 calibration on train only"]
  C --> E["ONNX Runtime CPU"]
  D --> E
  F["Image"] --> G["RGB letterbox"]
  G --> E --> H["Score filter and NMS"] --> I["Pixel boxes"]
```

```mermaid
flowchart LR
  A["benchmark.py"] --> B["detect.py"]
  T["test_detect.py"] --> B
  B --> C["models and SHA256SUMS"]
  D["training/train.py"] --> E["Ignored runs directory"]
```

## Inference contract

The CLI applies EXIF rotation before detection. The Python function accepts an already oriented Pillow image. Resize with bilinear interpolation, center on RGB 114 padding and divide by 255. Input `images` is float32 NCHW with batch one, including for INT8 models. Output `output0` has center x, center y, width, height and plate score along axis one. Coordinates use input pixels. Reverse padding and scaling before clipping to image bounds. Keep scores above the cutoff and suppress overlaps above 0.45 IoU. Stop after three boxes.

## Storage and trust

The loader checks local [digests](SHA256SUMS) before starting a session. These detect corruption. Obtain the manifest from a trusted revision. Only train on trusted local archives. The training script writes numbered files, excludes the test split and verifies pretrained weights. ONNX Runtime uses per-channel signed INT8 convolution weights with MinMax calibration. The final distribution focal loss projection stays in float.

The [benchmark report](benchmarks/results.json) records original and distributed INT8 checksums. Only the description metadata changed during packaging.
