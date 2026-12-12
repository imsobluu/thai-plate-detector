---
license: agpl-3.0
pipeline_tag: object-detection
library_name: onnx
language:
  - th
tags:
  - onnx
  - yolov8
  - license-plate-detection
  - int8
  - cpu
base_model: Ultralytics/YOLOv8
---

# Thai plate detector

Two YOLOv8n models locate license plates in vehicle photos using ONNX Runtime on CPU. They return rectangles and confidence scores. Reading the characters requires a separate OCR step.

- **320 × 320** is the default. The INT8 export had fewer extra boxes on the public validation set.
- **256 × 256** had the lowest mean latency in the paired CPU trials.
- **Independent training** started each resolution from the same COCO checkpoint.
- **Four exports** include static INT8 and FP32 at both sizes.
- **Local inference** reads one image and emits JSON without uploading it.

## Choose a model

| Input | INT8 | FP32 | Output shape |
|---|---|---|---|
| 320 × 320 | [3.17 MiB](models/plate-320-int8.onnx) | [11.55 MiB](models/plate-320-fp32.onnx) | 1 × 5 × 2100 |
| 256 × 256 | [3.15 MiB](models/plate-256-int8.onnx) | [11.54 MiB](models/plate-256-fp32.onnx) | 1 × 5 × 1344 |

## Quickstart

Use Python 3.12 from the [GitHub repository](https://github.com/imsobluu/thai-plate-detector).

```sh
git clone https://github.com/imsobluu/thai-plate-detector.git
cd thai-plate-detector
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -q
python detect.py photo.jpg --size 320 --precision int8 --threshold 0.05
```

Replace `photo.jpg` with an image you can use. The CLI applies EXIF rotation and prints width, height and up to three detections. Each `xyxy` array contains left, top, right and bottom in oriented image pixels. The default score cutoff is exploratory. Validate it on your own images.

## Measured performance

| Model | Mean per image | p95 | Peak RSS | Val matches | Val extras | Test matches | Test extras |
|---|---:|---:|---:|---:|---:|---:|---:|
| [320 INT8](models/plate-320-int8.onnx) | 48.1 ms | 102.9 ms | 94.7 MiB | 51/52 | 0 | 7/7 | 0 |
| [320 FP32](models/plate-320-fp32.onnx) | 91.2 ms | 168.5 ms | 109.5 MiB | 50/52 | 0 | 7/7 | 0 |
| [256 INT8](models/plate-256-int8.onnx) | 27.7 ms | 68.2 ms | 91.1 MiB | 51/52 | 2 | 7/7 | 0 |
| [256 FP32](models/plate-256-fp32.onnx) | 55.2 ms | 91.5 ms | 101.9 MiB | 51/52 | 2 | 7/7 | 0 |

Linux ARM64, 0.5 vCPU, 512 MiB, zero swap, one ONNX Runtime 1.31.1 CPU thread. Each export ran in its own container twice, in forward then reverse order. Each pass used 52 validation and 7 test images with three training warmups per split. Latency pools 118 samples per export, including ZIP reads, JPEG decoding, preprocessing, inference and filtering. Peak RSS is the higher process high-water mark. Scores above 0.05, NMS at 0.45 and one-to-one matching at IoU ≥ 0.50. Host load varied. See [all four exports](benchmarks/precision.json) and the [earlier INT8 trials](benchmarks/results.json).

Each image contained a plate. There were only seven test photos. These numbers cannot establish false positive rates on empty scenes or performance on distant, obscured, unusual or non-Thai plates. Both INT8 models missed one validation plate, on different photos. Review consequential decisions manually. Treat vehicle images and plate numbers as potentially sensitive.

## Evaluation and training

Download [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) in YOLOv8 format. Keep the ZIP outside the checkout. Run a single local pass with your own resource limits.

```sh
python benchmark.py /path/to/cmu.zip --size 320 --precision fp32 --split valid
python benchmark.py /path/to/cmu.zip --size 256 --precision int8 --split test
```

The benchmark counts one-to-one matches at IoU ≥ 0.50. Single-pass timing varies by machine. Verify downloaded weights with `shasum -a 256 -c SHA256SUMS`.

For training, use a separate CUDA environment with PyTorch, the inference dependencies, Ultralytics 8.4.165, PyYAML and ONNX 1.23.2. Download the [upstream checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). The [training script](training/train.py) verifies its SHA-256 before loading it.

```sh
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256
```

Each run uses a fresh directory under `runs/`. The recipe uses 141 training and 52 validation images, 15 epochs, AdamW, batch 16 and seed 17. INT8 calibration uses only training photos. GPU and library differences can change outputs. See [320 training metrics](training/320.csv) and [256 training metrics](training/256.csv).

## License and attribution

Released under [GNU AGPL v3](LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) through fine-tuning, ONNX export and quantization. See [Ultralytics licensing](https://www.ultralytics.com/license).

Training data by CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygon labels were converted to enclosing rectangles. Images and labels are excluded from the repository.

## Working with an agent

Ask your agent to read AGENTS.md and ARCHITECTURE.md, run the tests and check both input sizes before changing preprocessing.

[Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md)
