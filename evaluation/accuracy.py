"""Evaluate the four ONNX exports on a local CMU v1 YOLOv8 archive."""

import argparse
import contextlib
import hashlib
import io
import json
import zipfile

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detect import ROOT, detect, overlap, session
from evaluation.benchmark import label


def xywh(box):
    x, y, right, bottom = box
    return [x, y, right - x, bottom - y]


def metrics(samples):
    images, annotations, predictions = [], [], []
    tp = fp = fn = 0
    for i, (truth, boxes) in enumerate(samples, 1):
        images.append({"id": i})
        for target in truth:
            bbox = xywh(target)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )
        # Prefix of the same score-ranked NMS output used by the CLI.
        remaining = list(truth)
        for rank, box in enumerate(boxes):
            predictions.append(
                {
                    "image_id": i,
                    "category_id": 1,
                    "bbox": xywh(box["xyxy"]),
                    "score": box["score"],
                }
            )
            if rank >= 3 or box["score"] <= 0.05:
                continue
            scores = [overlap(box["xyxy"], target) for target in remaining]
            if scores and max(scores) >= 0.5:
                remaining.pop(scores.index(max(scores)))
                tp += 1
            else:
                fp += 1
        fn += len(remaining)
    if not annotations:
        raise ValueError("AP requires ground-truth plates")
    ap = ap50 = ap75 = ar100 = 0.0
    if predictions:
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = {
                "images": images,
                "categories": [{"id": 1, "name": "plate"}],
                "annotations": annotations,
            }
            gt.createIndex()
            evaluator = COCOeval(gt, gt.loadRes(predictions), "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            ap, ap50, ap75 = evaluator.stats[:3]
            ar100 = evaluator.stats[8]
    return {
        "images": len(images),
        "plates": len(annotations),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "map50": ap50,
        "map75": ap75,
        "map50_95": ap,
        "ar100": ar100,
    }


def samples(z, split, runtime):
    names = sorted(
        n
        for n in z.namelist()
        if n.startswith(split + "/images/") and n.endswith(".jpg")
    )
    for name in names:
        lines = (
            z.read(name.replace("/images/", "/labels/")[:-4] + ".txt")
            .decode()
            .splitlines()
        )
        with Image.open(io.BytesIO(z.read(name))) as im:
            truth = [label(line, *im.size) for line in lines if line.strip()]
            yield truth, detect(runtime, im, threshold=0.0, max_detections=100)


def report(z):
    models = {}
    for size in (320, 256):
        for precision in ("int8", "fp32"):
            key = f"{size}-{precision}"
            runtime = session(size, precision)
            path = ROOT / "models" / f"plate-{key}.onnx"
            results = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for split in ("valid", "test"):
                results[split] = metrics(samples(z, split, runtime))
            models[key] = results
    return {
        "protocol": "COCO bbox AP and AR, one class, scores > 0, maxDets 100. "
        "Precision, recall and F1 at score > 0.05, top 3, IoU >= 0.50. "
        "Both use NMS at 0.45. Values are fractions.",
        "models": models,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("archive")
    with zipfile.ZipFile(parser.parse_args(argv).archive) as z:
        print(json.dumps(report(z), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
