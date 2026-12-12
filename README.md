---
license: agpl-3.0
pipeline_tag: object-detection
library_name: onnx
base_model: Ultralytics/YOLOv8
base_model_relation: finetune
tags:
  - onnxruntime
  - yolov8
  - license-plate-detection
  - thai-license-plates
  - thailand
  - int8
  - fp32
  - cpu
---

# Thai plate detector

Two YOLOv8n models locate license plates in vehicle photos using ONNX Runtime on CPU. They return bounding boxes and confidence scores. Reading plate characters requires a separate OCR step.

- **320 INT8** is the default. It found 51 of 52 validation plates with no extra boxes. Both 320 exports avoided extra boxes, while each 256 export produced two.
- **256 INT8** was fastest at 27.7 ms per image and used the least memory at 91.1 MiB peak RSS.
- **Four exports** cover static INT8 and FP32 at each resolution. The loader verifies [SHA256SUMS](SHA256SUMS).
- **Training** started each resolution independently from the same COCO checkpoint. INT8 calibration used only training images.
- **Local inference** processes one image at a time without uploading it.

## Choose a model

| Input | INT8 | FP32 | Output shape |
|---|---|---|---|
| 320 × 320 | [3.17 MiB](models/plate-320-int8.onnx) | [11.55 MiB](models/plate-320-fp32.onnx) | 1 × 5 × 2100 |
| 256 × 256 | [3.15 MiB](models/plate-256-int8.onnx) | [11.54 MiB](models/plate-256-fp32.onnx) | 1 × 5 × 1344 |

Weights and code are hosted on [GitHub](https://github.com/imsobluu/thai-plate-detector) and mirrored on [Hugging Face](https://huggingface.co/imsobluu/thai-plate-detector). After installing `huggingface_hub`, download a single file with `huggingface_hub.hf_hub_download("imsobluu/thai-plate-detector", "models/plate-320-int8.onnx")` (Hugging Face stores >10 MiB FP32 exports via LFS/Xet).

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
| `--size` | `320` | `256`, `320` |
| `--precision` | `int8` | `int8`, `fp32` |
| `--threshold` | `0.05` | Float in `[0, 1]` (keeps scores strictly `> threshold`) |

Replace `photo.jpg` with a local image. The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with `width`, `height`, and up to three `plates`, each with `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels). Example output schema:

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

From Python, reuse a session across images (pass an already oriented `PIL.Image`, because `detect()` does not apply EXIF rotation):

```python
from PIL import Image, ImageOps
from detect import detect, session

runtime = session(size=320, precision="int8")
with Image.open("photo.jpg") as src:
    plates = detect(runtime, ImageOps.exif_transpose(src), threshold=0.05)
```

The default `0.05` score cutoff is exploratory. Validate it on your own images.

## Detection accuracy

Each CMU v1 validation and test image has one labeled plate. Validation has 52 images and test has just 7. The default **320 INT8** found 51 of 52 validation plates with no extra boxes. The small, plate-only test set gives little evidence about performance on new traffic or empty scenes.

| Split | Export | mAP@50 | mAP@75 | mAP@50–95 | Precision | Recall | F1 | AR@100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 320 INT8 | 99.93% | 92.89% | 79.46% | 100.00% | 98.08% | 99.03% | 82.31% |
| Validation | 320 FP32 | 99.93% | 95.47% | 79.61% | 100.00% | 96.15% | 98.04% | 82.88% |
| Validation | 256 INT8 | 99.59% | 97.38% | 77.43% | 96.23% | 98.08% | 97.14% | 82.12% |
| Validation | 256 FP32 | 99.47% | 97.27% | 78.28% | 96.23% | 98.08% | 97.14% | 82.69% |
| Test | 320 INT8 | 100.00% | 100.00% | 75.95% | 100.00% | 100.00% | 100.00% | 80.00% |
| Test | 320 FP32 | 100.00% | 100.00% | 78.10% | 100.00% | 100.00% | 100.00% | 80.00% |
| Test | 256 INT8 | 100.00% | 100.00% | 80.00% | 100.00% | 100.00% | 100.00% | 80.00% |
| Test | 256 FP32 | 100.00% | 100.00% | 79.03% | 100.00% | 100.00% | 100.00% | 80.00% |

**Precision, recall and F1** use the CLI defaults (score above 0.05, up to three boxes) and one-to-one matches at intersection over union (IoU) ≥ 0.50. Precision measures the share of detections that matched a plate. Recall measures the share of plates found. F1 is their harmonic mean.

**COCO box metrics** rank detections by score, retaining up to 100 per image above zero. This includes low-confidence boxes the CLI hides, so mAP@50 can exceed recall at the default cutoff. With one class, mAP equals plate AP. The 50 and 75 columns require IoU ≥ 0.50 and 0.75 respectively. mAP@50–95 and average recall (AR@100) average over ten IoU thresholds from 0.50 to 0.95 in steps of 0.05. Both evaluations use NMS at 0.45.

Reproduce [the accuracy report](benchmarks/accuracy.json) from the [CMU v1 YOLOv8 ZIP](#evaluation-and-training) with [accuracy.py](accuracy.py). The Mac and Linux ARM64 runs produced identical scores. The Linux container had 0.5 vCPU and 512 MiB of RAM. Only evaluation requires pycocotools.

```sh
python -m pip install pycocotools==2.0.11
python accuracy.py /path/to/cmu.zip
```

## Measured performance

| Model | Mean per image | p95 | Peak RSS | Val matches | Val extras | Test matches | Test extras |
|---|---:|---:|---:|---:|---:|---:|---:|
| [320 INT8](models/plate-320-int8.onnx) | 48.1 ms | 102.9 ms | 94.7 MiB | 51/52 | 0 | 7/7 | 0 |
| [320 FP32](models/plate-320-fp32.onnx) | 91.2 ms | 168.5 ms | 109.5 MiB | 50/52 | 0 | 7/7 | 0 |
| [256 INT8](models/plate-256-int8.onnx) | 27.7 ms | 68.2 ms | 91.1 MiB | 51/52 | 2 | 7/7 | 0 |
| [256 FP32](models/plate-256-fp32.onnx) | 55.2 ms | 91.5 ms | 101.9 MiB | 51/52 | 2 | 7/7 | 0 |

Linux ARM64, 0.5 vCPU, 512 MiB, zero swap, one ONNX Runtime 1.31.1 CPU thread. Each export ran in its own container twice, in forward then reverse order (`320-int8`, `320-fp32`, `256-int8`, `256-fp32`, then reversed). Each pass evaluated 52 validation and 7 test images with three training warmups per split. Latency pools 118 samples per export, including ZIP reads, JPEG decoding, preprocessing, inference, and filtering. Peak RSS is the higher process high-water mark. Boxes require score `> 0.05`, NMS IoU `<= 0.45`, top three detections, and one-to-one matching at IoU `>= 0.50`. See [all four exports](benchmarks/precision.json) and the [earlier INT8 trials](benchmarks/results.json).

### Interpreting the results

- At the default cutoff, 320 FP32 missed two validation plates. The other three exports missed one each. The INT8 models missed different photos.
- The [validation sweep](benchmarks/results.json) informed the choice of 0.05. Raising the cutoff to 0.20 reduced matches to 46/52 for 320 INT8 and 47/52 for 256 INT8. Lowering it to 0.03 added two extra boxes for 320 INT8.
- The training and evaluation images were 640 × 640 squares. Calibration saw no letterbox padding. Check non-square photos, empty scenes, multiple plates and distant or obscured plates separately.
- Host load varied. The [two validation passes](benchmarks/precision.json) averaged 34.8 and 60.3 ms for 320 INT8, versus 26.2 and 29.2 ms for 256 INT8. Earlier [paired INT8 trials](benchmarks/results.json) averaged 39.9 and 30.7 ms respectively. Timings exclude HTTP, queueing and OCR.

Review consequential decisions manually. Treat vehicle images and plate numbers as potentially sensitive.

## Evaluation and training

Download [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) in YOLOv8 format and keep the ZIP outside the checkout. Run a single local split pass with `benchmark.py`:

```sh
python benchmark.py /path/to/cmu.zip --size 320 --precision fp32 --split valid
python benchmark.py /path/to/cmu.zip --size 256 --precision int8 --split valid
```

`benchmark.py` defaults to `--size 320 --precision int8 --split valid`, evaluates one split per call at the hardcoded `0.05` cutoff (no `--threshold` flag), reads archive JPEGs without EXIF transposition, and prints JSON match counts (`matched`, `extra`) at IoU `>= 0.50` plus single-pass `mean_ms` and `p95_ms`. It does not report peak RSS or run the pooled multi-split forward/reverse container harness used for [benchmarks/precision.json](benchmarks/precision.json) and [benchmarks/results.json](benchmarks/results.json) (that harness is not included in this repository). Reserve `--split test` for final checks only. Do not use it to tune thresholds. Verify shipped weights with `sha256sum -c SHA256SUMS` (Linux) or `shasum -a 256 -c SHA256SUMS` (macOS).

For training, use a separate CUDA environment with PyTorch, the inference dependencies, Ultralytics 8.4.165, PyYAML, and ONNX 1.23.2. Download the [upstream checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). [training/train.py](training/train.py) verifies its SHA-256 before loading it.

```sh
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256
```

`training/train.py` writes to the fixed directory `runs/<size>` (`exist_ok=False`), so rename an existing `runs/320` or `runs/256` before re-running that size.

It validates exact CMU v1 split counts (`141` train, `52` val) and `640 × 640` `.jpg` inputs (the reference archive SHA-256 is recorded in [benchmarks/results.json](benchmarks/results.json)), disables third-party tracker keys (`wandb`, `mlflow`, `comet`, `hub`, `clearml`, `neptune`, `raytune`, `dvc`) in global Ultralytics `settings`, trains for 15 epochs (AdamW, `lr0=0.001`, batch 16, seed 17, `patience=5`, `amp=False`, no flips/mosaic), and exports `best.pt` (epoch 13 in both [training/320.csv](training/320.csv) and [training/256.csv](training/256.csv)).

Outputs are written to `runs/<size>/fit/weights/best.onnx` (FP32) and `runs/<size>/detector-int8.onnx` (static INT8 calibrated on the 141 training images only). `train.py` does not copy files into `models/`, rewrite ONNX `description` metadata, or update [SHA256SUMS](SHA256SUMS). To package rebuilt weights, copy them to `models/plate-<size>-{fp32,int8}.onnx` and regenerate `SHA256SUMS` manually. GPU and library differences can change outputs.

## License and attribution

Released under [GNU AGPL v3](LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) through fine-tuning, ONNX export, and quantization. See [Ultralytics licensing](https://www.ultralytics.com/license).

Training data by CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygon labels were converted to enclosing rectangles. Images and labels are excluded from the repository.

## Working with an agent

Ask your agent to read [AGENTS.md](AGENTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md), run `python -m unittest -q` and checksum verification, and evaluate all four exports (`256`/`320` × `int8`/`fp32`) before changing preprocessing or weights.

[Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md)
