"""Measure CPU latency and match boxes on a local CMU YOLOv8 archive."""

import argparse
import io
import json
import time
import zipfile

import numpy as np
from PIL import Image

from detect import detect, overlap, session


def label(line, width, height):
    category, *values = map(float, line.split())
    if category != 0 or len(values) < 4 or len(values) % 2:
        raise ValueError("Expected a single-class detection box or polygon")
    if len(values) == 4:
        x, y, w, h = values
        xs, ys = [x - w / 2, x + w / 2], [y - h / 2, y + h / 2]
    else:
        xs, ys = values[::2], values[1::2]
    return [width * min(xs), height * min(ys), width * max(xs), height * max(ys)]


def evaluate(z, side, split, precision="int8"):
    runtime = session(side, precision)

    def files(part):
        return sorted(
            n
            for n in z.namelist()
            if n.startswith(part + "/images/") and n.endswith(".jpg")
        )

    fileset = files(split)
    if not fileset:
        raise ValueError("Missing split")
    times = []
    matched = extra = plates = 0
    warmup = files("train")[:3]
    for i, name in enumerate(warmup + fileset):
        start = time.perf_counter()
        with Image.open(io.BytesIO(z.read(name))) as im:
            boxes = detect(runtime, im)
        elapsed = (time.perf_counter() - start) * 1000
        if i < len(warmup):
            continue
        times.append(elapsed)
        lines = (
            z.read(name.replace("/images/", "/labels/")[:-4] + ".txt")
            .decode()
            .splitlines()
        )
        truth = [label(line, *im.size) for line in lines if line.strip()]
        plates += len(truth)
        for box in boxes:
            scores = [overlap(box["xyxy"], t) for t in truth]
            if scores and max(scores) >= 0.5:
                truth.pop(scores.index(max(scores)))
                matched += 1
            else:
                extra += 1
    return {
        "side": side,
        "precision": precision,
        "split": split,
        "images": len(times),
        "plates": plates,
        "matched": matched,
        "extra": extra,
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("archive")
    p.add_argument("--size", choices=(256, 320), type=int, default=320)
    p.add_argument("--precision", choices=("int8", "fp32"), default="int8")
    p.add_argument("--split", choices=("valid", "test"), default="valid")
    args = p.parse_args(argv)
    with zipfile.ZipFile(args.archive) as z:
        print(json.dumps(evaluate(z, args.size, args.split, args.precision)))


if __name__ == "__main__":
    main()
