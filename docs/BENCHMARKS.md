# Comparing the six ONNX exports

We ran the four local exports and the [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors at 256 and 384 pixels. All six used the same CMU images, CPU quota and scoring code. Only the four local exports were fine-tuned on CMU here. The baselines' training overlap with CMU is unknown. We do not redistribute their weights.

![Mean latency, CMU validation AP and peak memory by export](comparison.svg)

## Accuracy and resource use

The first four metrics use only CMU validation. Median and p95 refer to pipeline time.

| Model | AP50 | AP50–95 | Precision | Recall | Graph mean ms | Pipeline mean ms | Median ms | p95 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 99.93% | 79.46% | 100.00% | 98.08% | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| 320 FP32 | 99.93% | 79.61% | 100.00% | 96.15% | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| 256 INT8 | 99.59% | 77.43% | 96.23% | 98.08% | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| 256 FP32 | 99.47% | 78.28% | 96.23% | 98.08% | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| YOLOv9-T 256 | 100.00% | 59.58% | 85.25% | 100.00% | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| YOLOv9-T 384 | 100.00% | 60.37% | 85.25% | 100.00% | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

**Graph** measures the wall time of ONNX Runtime's `session.run` only. The two YOLOv9 graphs include non-maximum suppression (NMS). Our four graphs return raw predictions, so compare **pipeline** time when choosing a deployment. This includes ZIP reads, JPEG decode, RGB bilinear letterboxing, normalization, inference, filtering and NMS. It excludes model startup, HTTP, queueing, OCR and evaluation. CPU quota throttling can affect both timings. Peak RSS is the higher Linux process high-water mark recorded after the timed phase, before accuracy scoring. It excludes container page cache.

The host was an Apple M2 with a four-core Colima Linux ARM64 VM. Each fresh container ran one export at 0.5 vCPU and 512 MiB with swap disabled. ONNX Runtime 1.31.1 used one CPU thread with spinning off. Each pass warmed up on three training images before each split, then timed 52 validation and seven test images, batch one. The second pass reversed model order. Timing pools 118 samples per export. Accuracy counts each image once. See [raw graph and pipeline timing pairs, metrics and versions](../benchmarks/comparison.json).

For the comparison, all exports use NMS at 0.45 IoU. COCO AP ranks up to 100 detections per image above 0.001, the score floor in the baseline graphs. The [original four-export evaluation](../benchmarks/accuracy.json) retains scores above zero. For precision, recall, F1, negative tests and timed inference we use at most three boxes above 0.05. A match requires IoU ≥ 0.50. This shared cutoff is our CLI default and was chosen using CMU validation data. It is not tuned for the baselines. Scores differ in calibration, so a shared cutoff does not put models at equal recall or precision.

## External test on Vehicle Registration Plates

We used the [pinned VRP test split](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) (CC BY 4.0) with 902 plates in 882 photos. All six ran at the same resource limits and thresholds as the CMU comparison. These were accuracy-only runs. We did not tune on these images. The country mix and possible overlap with the baselines’ training data are unknown.

![Recall on CMU validation and VRP test](recall.svg)

| Model | AP50 | AP50–95 | Precision | Recall | F1 | Matches | Extra boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 320 INT8 | 68.96% | 33.40% | 85.88% | 56.65% | 68.27% | 511 | 84 |
| 320 FP32 | 67.19% | 32.78% | 83.05% | 54.88% | 66.09% | 495 | 101 |
| 256 INT8 | 66.62% | 34.84% | 80.47% | 57.54% | 67.10% | 519 | 126 |
| 256 FP32 | 67.15% | 35.29% | 79.85% | 57.98% | 67.18% | 523 | 132 |
| YOLOv9-T 256 | 93.93% | 53.45% | 85.25% | 93.57% | 89.22% | 844 | 146 |
| YOLOv9-T 384 | 96.24% | 56.40% | 90.55% | 95.57% | 92.99% | 862 | 90 |

Both YOLOv9-T models found more plates on VRP. This result and the CMU ranking illustrate why a comparison on familiar cameras alone is insufficient. Inspect the [full VRP results](../benchmarks/transfer.json) before selecting a model.

## Negative scenes

| Model | Natural FPPI | Images affected | Masked FPPI | Images affected |
|---|---:|---:|---:|---:|
| 320 INT8 | 0.031 | 3/97 | 0.017 | 1/59 |
| 320 FP32 | 0.031 | 3/97 | 0.051 | 3/59 |
| 256 INT8 | 0.021 | 2/97 | 0.085 | 5/59 |
| 256 FP32 | 0.010 | 1/97 | 0.119 | 7/59 |
| YOLOv9-T 256 | 0.557 | 38/97 | 1.305 | 56/59 |
| YOLOv9-T 384 | 0.567 | 44/97 | 1.085 | 52/59 |

FPPI counts extra boxes divided by images. Affected images have at least one detection. Each group measures something different.

- **Natural backgrounds** use 97 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) photographs selected visually before scoring to exclude visible license plates and ambiguous traffic scenes. The [index list](../compare.py) refers to sorted JPEG paths in the pinned archive. This is a small convenience sample with no independent annotation review.
- **Masked vehicles** use the 59 CMU validation and test photos. We covered each labeled box and an eight-pixel margin with RGB (114, 114, 114). These artificial edges and vehicle context can trigger detections. This stress test cannot estimate false alarms in real traffic.

The two groups are reported separately. Neither establishes a production false-alarm rate. A deployment study should include unmodified, independently labeled images without plates from the actual cameras.

## Reproduce the comparison

Use Docker, Python 3.12 and the [inference dependencies](../requirements.txt) from the checkout root. Use a new directory outside the checkout. Save the original [CMU v1 YOLOv8 archive](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) as `cmu.zip` there. The original polygon-label ZIP used for this evaluation has SHA-256 `5fcf850dfdad6b5a8b4564e21aefd9e6a37090f191e13276a9fdedc045baa229`. The normalized box archive used for training has a different digest. Check the terms for each upstream asset before use.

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

The runner checks the baseline and COCO128 digests. It requires a new `passes` directory name on each run. The published run used the same pinned Python base and numerical dependencies with pycocotools 2.0.11 mounted separately. The [Dockerfile](../Dockerfile.comparison) installs it inside the image. Timing varies with hardware and load. To update the figure after reviewing a new report, replace `benchmarks/comparison.json` and run `python plot_comparison.py`.


To repeat the separate VRP evaluation, use the same directory and image. The script verifies the archived test split before scoring.

```sh
curl -fLsS https://huggingface.co/datasets/keremberke/license-plate-object-detection/resolve/a51194c739991abb50ac8afe14704aa99a66cf51/data/test.zip -o "$data/vrp.zip"
sh run_transfer.sh "$data" "$data/vrp-passes" > "$data/transfer.json"
```

## Reproduce external accuracy and check for overlap

The [external evaluation](../benchmarks/external.json) uses the same score floor of zero as [accuracy.py](../accuracy.py), including for AP by box area. It covers the four local exports. The separate six-model VRP comparison above uses a 0.001 floor to accommodate the baseline graphs. Fixed-cutoff counts at 0.05 agree between both evaluations.

Use the CMU and VRP archives from the preceding commands. Repack only the test directory from the [AU Parking v4 mirror](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (CC BY 4.0) with `test/images/` and `test/labels/` at the ZIP root. For example, from the root of a local copy of that revision run `zip -r "$data/au-test.zip" test/images test/labels`. ZIP metadata can change the archive digest. Compare content digests in the [audit report](../benchmarks/audit.json).

From the detector checkout run the following commands in the Python environment used for inference.

```sh
python -m pip install pycocotools==2.0.11
python audit.py --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/audit.json"
python external.py --cmu "$data/cmu.zip" --vrp "$data/vrp.zip" --au "$data/au-test.zip" --output "$data/external.json"
```

The audit compares digests, filenames, downsampled pixel correlations, perceptual hashes and timestamp prefixes. No exact CMU train/validation/test image repeats were found. A loose perceptual hash screen (distance ≤ 6) flagged one train–validation pair and one train–test pair. Neither cleared the stricter distance ≤ 4 screen. Ten validation and two test images share timestamp prefixes with training images, which may reflect related captures or simultaneous uploads. All seven CMU test image stems appear in AU Parking. Scores on these test sets may be correlated. Do not combine them into a larger independent test sample.

### Excluding the shared images

Each of the seven shared source stems also has matching plate coordinates. The AU photos have different pixels after preprocessing. [Re-evaluating the exploratory subset](../benchmarks/sensitivity.json) without those seven leaves 101 photos and 124 plates. The cutoff is unchanged.

| Export | Matches | Extra boxes | Recall | AP50–95 |
|---|---:|---:|---:|---:|
| 320 INT8 | 82 | 3 | 66.13% | 48.01% |
| 320 FP32 | 84 | 2 | 67.74% | 48.45% |
| 256 INT8 | 82 | 6 | 66.13% | 46.67% |
| 256 FP32 | 84 | 7 | 67.74% | 46.31% |

Run `python sensitivity.py "$data/cmu.zip" "$data/au-test.zip"` to repeat this check.
