"""Validate and pool the per-container reports from evaluation/run_reference.sh."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation import ROOT
from evaluation.compare_reference import REFERENCE
from evaluation.external import verify_metric_invariants


def expected():
    models = {"rtdetr": REFERENCE}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, filename = line.split()
        models[Path(filename).stem.replace("plate-", "cmu-")] = sha
    return models


def validate(models):
    hashes = expected()
    if set(models) != set(hashes):
        raise ValueError("Incomplete comparison")
    protocols = set()
    for key, row in models.items():
        protocols.add((row["archive_sha256"], row["arch"], row["runtime"]))
        if row["model"] != key or row["sha256"] != hashes[key]:
            raise ValueError(f"Incorrect model identity for {key}")
        if (row["cpu"], row["memory_bytes"], row["swap_bytes"]) != (
            "50000 100000",
            536870912,
            0,
        ):
            raise ValueError("Resource limits differ")
        times = np.asarray(row["samples_ms"])
        if (
            times.shape != (52,)
            or not np.isfinite(times).all()
            or times.min() <= 0
            or not np.isclose(times.mean(), row["mean_ms"])
            or not np.isclose(np.percentile(times, 95), row["p95_ms"])
        ):
            raise ValueError(f"Invalid timings for {key}")
        metrics = row["metrics"]
        verify_metric_invariants(metrics, key)
        if metrics["images"] != 52 or metrics["plates"] != 52:
            raise ValueError("Expected 52 images and plates")
    if len(protocols) != 1:
        raise ValueError("Mixed archives, architectures or runtimes")


def summarize(directory):
    models = {
        key: json.loads((directory / f"{key}.json").read_text()) for key in expected()
    }
    validate(models)
    return {
        "dataset": "CMU v1 validation (52 square JPEGs). In-domain for CMU, transfer for VRP and RT-DETR.",
        "timing": "Two warmups, one serial pass per model. Wall time from JPEG decode through top-3 postprocessing. Excludes ZIP read, session construction and COCO evaluation. Peak process RSS sampled before scoring.",
        "metrics": "COCO bbox AP at score > 0 (max 100). Precision/recall at score > 0.05, IoU >= 0.5, top 3. YOLO NMS 0.45, RT-DETR no NMS. Fractions.",
        "reference": {
            "source": "justjuu/rtdetr-v2-license-plate-detection",
            "revision": "0ca7598f58649fe4a27db22ad72dca7be70314b1",
            "format": "portable FP32 ORT",
        },
        "models": models,
    }


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args(argv)
    print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
