"""Re-score the exploratory AU vehicle subset without shared CMU source stems."""

import argparse
import io
import json
import zipfile

from PIL import Image

from detect import detect, session
from evaluation.audit import content_sha256, load_yolo_split, split_au_records
from evaluation.external import evaluate_metrics, verify_model_digests


def evaluate(cmu, au):
    with zipfile.ZipFile(cmu) as z:
        stems = {
            r.rf_stem
            for split in ("train", "valid", "test")
            for r in load_yolo_split(z, split)
        }
    with zipfile.ZipFile(au) as z:
        subset, _ = split_au_records(load_yolo_split(z, "test"))
        unique = [r for r in subset if r.rf_stem not in stems]
        results = {}
        for key, digest in verify_model_digests().items():
            size, precision = key.split("-")
            runtime = session(int(size), precision)
            rows = []
            for r in unique:
                with Image.open(io.BytesIO(z.read(r.sort_key))) as im:
                    boxes = detect(runtime, im, threshold=0, max_detections=100)
                rows.append((r.boxes, boxes))
            results[key] = {"sha256": digest, **evaluate_metrics(rows)}
    return {
        "subset": "AU test, widest label below half image width, excluding all source stems in any CMU split. Exploratory only. Same protocol as evaluation/external.py.",
        "removed_images": len(subset) - len(unique),
        "content_sha256": content_sha256(unique),
        "models": results,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("cmu")
    parser.add_argument("au")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(args.cmu, args.au), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
