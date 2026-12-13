"""Pool two independent container passes and preserve raw anonymous timings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ORDER = ["320-int8", "320-fp32", "256-int8", "256-fp32", "256-v9", "384-v9"]


def summarize(rows):
    a = np.asarray(rows)
    if (
        a.shape != (118, 2)
        or not np.isfinite(a).all()
        or (a <= 0).any()
        or (a[:, 0] > a[:, 1]).any()
    ):
        raise ValueError("Expected two passes of 59 [graph, pipeline] timing pairs")
    return {
        name: {
            "mean": round(float(x.mean()), 3),
            "median": round(float(np.median(x)), 3),
            "p95": round(float(np.percentile(x, 95)), 3),
        }
        for name, x in zip(("graph_ms", "pipeline_ms"), a.T, strict=True)
    }


def combine(folder, archive):
    with archive.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = {
        "cmu_zip_sha256": sha,
        "protocol": "Fresh Linux containers, 0.5 vCPU, 512 MiB, no swap, one ORT thread. Forward then reverse order. Each pass warms on 3 train images before each split and records 52 valid then 7 test images. Each pair is [ORT graph ms, full ZIP to filtered boxes ms]. RSS measured before separate scoring. Counts and AP from first pass only. AP score > 0.001, max 100. P/R/F1 and negatives use score > 0.05, max 3. NMS IoU 0.45, match IoU 0.50. YOLOv9 graph includes NMS.",
        "order": ORDER,
        "models": {},
    }
    for key in ORDER:
        first, second = [
            json.loads((folder / f"{key}.{i}.json").read_text()) for i in (1, 2)
        ]
        for field in ("model", "sha256", "platform"):
            if first[field] != second[field] or first["model"] != key:
                raise ValueError("Inconsistent passes")
        pairs = [p["timings_ms"] for p in (first, second)]
        if any(len(x) != 59 for x in pairs):
            raise ValueError("Incomplete pass")
        result["models"][key] = {
            **first,
            **summarize(pairs[0] + pairs[1]),
            "peak_rss_mib": round(
                max(first["peak_rss_mib"], second["peak_rss_mib"]), 3
            ),
            "timings_ms": pairs,
        }
    return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(combine(args.folder, args.archive), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
