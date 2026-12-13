"""Compare models on VRP using the same AP floor and container as evaluation/compare.py."""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

from detect import detect, session
from evaluation.accuracy import metrics
from evaluation.compare import baseline, digest, end_to_end, jpeg

VRP_SHA = "8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026"


def predictions(archive, model, predict):
    coco = json.loads(archive.read("_annotations.coco.json"))
    truth = defaultdict(list)
    for obj in coco["annotations"]:
        x, y, w, h = obj["bbox"]
        if obj["iscrowd"] or obj["category_id"] != 0 or min(w, h) <= 0:
            raise ValueError("Unexpected VRP annotation")
        truth[obj["image_id"]].append([x, y, x + w, y + h])
    for row in coco["images"]:
        with jpeg(archive, row["file_name"]) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError("Unexpected image dimensions")
            yield truth[row["id"]], predict(model, im, 0.001, max_detections=100)


def evaluate(data, key):
    size, precision = key.split("-")
    if precision == "v9":
        model = baseline(data / f"{size}.onnx")
        predict = end_to_end
    else:
        model = session(int(size), precision)
        predict = detect
    path = data / "vrp.zip"
    if digest(path) != VRP_SHA:
        raise ValueError("Expected pinned Vehicle Registration Plates test ZIP")
    with zipfile.ZipFile(path) as z:
        return metrics(predictions(z, model, predict))


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(Path("/data"), args.model), allow_nan=False))


if __name__ == "__main__":
    main()
