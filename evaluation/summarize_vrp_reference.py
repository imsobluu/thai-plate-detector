"""Pool capped VRP workers in COCO annotation order, including score ties."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from evaluation import ROOT
from evaluation.compare_reference import REFERENCE, digest
from evaluation.external import evaluate_metrics
from evaluation.vrp_curves import _load_coco_archive_index, match_image_detections
from evaluation.vrp_reference import VRP_SHA


def operating_point(rows, cutoff):
    total = tp = detections = 0
    for truth, boxes in rows:
        top = [b for b in boxes[:3] if b["score"] > cutoff]
        hits = match_image_detections(
            truth,
            [b["score"] for b in top],
            np.array([b["xyxy"] for b in top], dtype=float),
        )
        total += len(truth)
        tp += int(hits.sum())
        detections += len(top)
    return {
        "tp": tp,
        "fp": detections - tp,
        "fn": total - tp,
        "precision": tp / max(1, detections),
        "recall": tp / total,
        "f1": 2 * tp / (total + detections),
    }


def read_records(directory, model, count):
    records = {}
    paths = sorted(directory.glob(f"{model}-*.jsonl"))
    for path in paths:
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                i = record["index"]
                if (
                    i in records
                    or not 0 <= i < count
                    or record["model"] != model
                    or record["limits"] != ["50000 100000", "536870912", "0"]
                    or not np.isfinite(record["ms"])
                    or record["ms"] <= 0
                ):
                    raise ValueError(
                        f"Invalid or repeated measurement for {model} at {i}"
                    )
                records[i] = record
    if len(records) != count:
        raise ValueError(f"{model}: only {len(records)}/{count} images")
    return [records[i] for i in range(count)], len(paths)


def summarize(directory, model, truth):
    records, workers = read_records(directory, model, len(truth))
    rows = [(gt, rec["predictions"]) for gt, rec in zip(truth, records, strict=True)]
    times = np.array([r["ms"] for r in records])
    metrics = evaluate_metrics(rows)
    if metrics["plates"] != 902 or metrics["images"] != 882:
        raise ValueError("Unexpected VRP test size")
    if any(metrics[k] != v for k, v in operating_point(rows, 0.05).items()):
        raise ValueError("Top-three scoring mismatch")
    sha = REFERENCE
    if model != "rtdetr":
        sha = digest(ROOT / "models" / f"vrp-{model}-int8.onnx")
    return {
        "sha256": sha,
        "workers": workers,
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_rss_mib": max(r["rss"] for r in records) / 1024,
        "metrics": metrics,
        "score_above_020": operating_point(rows, 0.20),
    }


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--models",
        nargs="+",
        choices=["rtdetr", "256", "320", "480", "640"],
        default=["rtdetr", "256", "320", "480", "640"],
    )
    args = p.parse_args(argv)
    if digest(args.archive) != VRP_SHA:
        raise ValueError("Expected pinned VRP test ZIP")
    with zipfile.ZipFile(args.archive) as z:
        _, images, labels = _load_coco_archive_index(z)
        truth = [labels[im["id"]] for im in images]
    report = {
        "dataset": "Vehicle Registration Plates v1 test, 882 images and 902 plates",
        "archive_sha256": VRP_SHA,
        "limits": "Per worker: 0.5 vCPU, 512 MiB, no swap. Single-threaded ORT CPU on Linux.",
        "timing": "Two warmups per worker. One pass. Per-image JPEG decode, preprocessing, inference and top-three postprocessing. Excludes ZIP read, model load, scoring, OCR and queueing. Mean across images, maximum worker RSS. Workers may share a host.",
        "accuracy": "COCO AP, top 100 above zero. Fixed cutoff >0.05 and additional >0.20 results use top 3, IoU >=0.50. RT-DETR FP32 uses direct 640x640 RGB bilinear resize, floor/ceil in original coordinates, no NMS. VRP YOLOv8n INT8 uses letterboxing and NMS at 0.45.",
        "models": {
            ("rtdetr" if model == "rtdetr" else f"vrp-{model}-int8"): summarize(
                args.directory, model, truth
            )
            for model in args.models
        },
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
