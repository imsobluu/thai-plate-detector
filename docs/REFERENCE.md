# CMU validation comparison with RT-DETR

This experiment evaluates all 12 YOLOv8n exports and one RT-DETRv2 reference on the same 52 labeled images from the CMU v1 validation split. Each image is a 640 × 640 JPEG with one annotated plate. The split was used for CMU checkpoint selection and confidence analysis. For the VRP models and RT-DETR this is a transfer evaluation. Differences between families reflect training data as well as architecture and input resolution.

## Results

![Mean and p95 latency by model on a logarithmic axis](reference.svg)

AP is COCO bounding-box average precision for one class. AP50 uses IoU 0.50. AP50–95 averages ten IoU thresholds from 0.50 to 0.95. Precision and recall use the three highest-scoring detections above 0.05 and one-to-one matching at IoU ≥ 0.50. The AP calculation uses up to 100 predictions with scores above zero. YOLOv8n applies NMS at IoU 0.45. RT-DETR uses its ranked queries without NMS.

<!-- BEGIN GENERATED: reference-cmu-52 -->
| Model | Input | Split status | Precision | Recall (TP/52) | AP50 | AP50–95 | Mean (ms) | p95 (ms) | Peak RSS (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETRv2 FP32` *(external)* | 640 | Transfer | 83.87% | 100.00% (52/52) | 100.00% | 66.05% | 4157.2 | 5686.1 | 440.5 |
| `plate-320-int8` *(default)* | 320 | In-domain | 100.00% | 98.08% (51/52) | 99.93% | 79.46% | 42.8 | 83.4 | 94.7 |
| `plate-320-fp32` | 320 | In-domain | 100.00% | 96.15% (50/52) | 99.93% | 79.61% | 82.5 | 100.9 | 107.9 |
| `plate-256-int8` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.59% | 77.43% | 43.0 | 96.5 | 91.8 |
| `plate-256-fp32` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.47% | 78.28% | 53.1 | 87.8 | 102.8 |
| `vrp-256-int8` | 256 | Transfer | 81.25% | 100.00% (52/52) | 99.89% | 56.45% | 31.2 | 65.0 | 91.9 |
| `vrp-256-fp32` | 256 | Transfer | 82.54% | 100.00% (52/52) | 99.89% | 57.68% | 59.8 | 93.3 | 102.8 |
| `vrp-320-int8` | 320 | Transfer | 74.29% | 100.00% (52/52) | 100.00% | 54.66% | 37.2 | 74.5 | 94.6 |
| `vrp-320-fp32` | 320 | Transfer | 77.61% | 100.00% (52/52) | 100.00% | 54.31% | 73.9 | 101.7 | 108.1 |
| `vrp-480-int8` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 53.76% | 77.8 | 99.1 | 112.8 |
| `vrp-480-fp32` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 54.30% | 175.2 | 225.2 | 124.3 |
| `vrp-640-int8` | 640 | Transfer | 74.29% | 100.00% (52/52) | 99.21% | 48.95% | 127.9 | 183.2 | 144.0 |
| `vrp-640-fp32` | 640 | Transfer | 72.22% | 100.00% (52/52) | 98.90% | 50.15% | 259.9 | 306.6 | 148.0 |
<!-- END GENERATED: reference-cmu-52 -->

A single missed plate changes recall by 1.92 percentage points. The sample contains no plate-free scenes. It cannot establish a background false-positive rate or predict accuracy on portrait evidence. The [full report](../benchmarks/results/reference.json) includes detection counts, confidence intervals, AP by size and individual latency samples.

## Runtime protocol

The benchmark runs each model in a separate Linux aarch64 container with 0.5 vCPU, 512 MiB of memory and no swap. ONNX Runtime 1.31.1 uses one CPU thread and a single image per invocation. Two warm-up calls precede a single measured pass in filename order. Wall time covers JPEG decoding, RGB preprocessing, inference and postprocessing. The harness reuses the graph output for a separate, untimed AP calculation.

Peak RSS is the process high-water mark before COCO scoring. It includes model initialization and Python overhead. The memory limit applies to the whole container. File reads, model loading, queueing, OCR and downstream decisions are excluded from latency. With only 52 timings per model, p95 is sensitive to CPU throttling and host activity. The [other benchmarks](BENCHMARKS.md) use different input populations and repetition counts.

## Reference artifact

The reference is a portable FP32 ORT conversion of [justjuu/rtdetr-v2-license-plate-detection](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1). The conversion used a static 640 × 640 input and level 2 CPU optimizations. The runner disables additional graph optimization and the CPU memory arena for this converted graph. The YOLO exports use the [standard inference session](../detect.py).

| Artifact | SHA-256 |
|:--|:--|
| Intermediate FP32 ONNX | `ee54743d067903751fd23907940e48c0136375df8fedc6165d7086183895174c` |
| Portable FP32 ORT | `401b980c7f49a8dda0c34158dacffd4d77c90be4825b3874fbc72a09ee0e7d5f` |

The converted file is external to this repository. Reproducing the RT-DETR row requires that exact binary. A fresh conversion may have different graph optimizations or serialization.

## Reproduction

Run from the repository root with Docker and cgroup v2. The input files must be readable by container user 65532. Install the [runtime dependencies](../requirements.txt) and `pycocotools==2.0.11` for local aggregation.

```sh
docker build -f Dockerfile.comparison -t plate-comparison .
sh evaluation/run_reference.sh /path/to/cmu-v1.zip /path/to/model.ort /path/to/output
python -m evaluation summarize-reference /path/to/output > runs/reference.json
```

To measure a single YOLO export without the external model, use the same image and limits:

```sh
docker run --rm --read-only --cap-drop ALL --network none \
  --cpus=0.5 --memory=512m --memory-swap=512m \
  -v "$PWD:/repo:ro" -v /path/to/cmu-v1.zip:/cmu.zip:ro -w /repo \
  --entrypoint python plate-comparison -B -m evaluation compare-reference vrp-480-int8 /cmu.zip
```
