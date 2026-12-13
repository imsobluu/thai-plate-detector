"""Evaluate all VRP exports on a public single-class COCO ZIP."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from detect import FAMILIES, ROOT, session
from evaluation.external import coco_samples, evaluate_metrics


def evaluate(archive, size, precision):
    model = ROOT / "models" / f"vrp-{size}-{precision}.onnx"
    runtime = session(size, precision, family="vrp")
    with zipfile.ZipFile(archive) as z:
        metrics = evaluate_metrics(coco_samples(z, runtime))
    return {"sha256": hashlib.sha256(model.read_bytes()).hexdigest(), **metrics}


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    results = {
        f"vrp-{s}-{p}": evaluate(args.archive, s, p)
        for s in FAMILIES["vrp"]
        for p in ("int8", "fp32")
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
