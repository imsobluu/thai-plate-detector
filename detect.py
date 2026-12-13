"""Single-image, CPU-only Thai plate detection with ONNX Runtime."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


FAMILIES = {"cmu": (256, 320), "vrp": (256, 320, 480, 640)}


def session(size=320, precision="int8", *, family="cmu"):
    if size not in FAMILIES.get(family, ()) or precision not in ("int8", "fp32"):
        raise ValueError("Unknown export")
    prefix = "plate" if family == "cmu" else "vrp"
    name = f"models/{prefix}-{size}-{precision}.onnx"
    checks = dict(
        line.split()[::-1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    )
    model = (ROOT / name).read_bytes()
    if hashlib.sha256(model).hexdigest() != checks[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    for pool in ("inter", "intra"):
        options.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def overlap(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return intersection / max(1e-12, area(a) + area(b) - intersection)


def detect(runtime, image, threshold=0.05, *, max_detections=3):
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    size = runtime.get_inputs()[0].shape[2]
    w, h = image.size
    scale = size / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - a) // 2, (size - b) // 2
    frame = Image.new("RGB", (size, size), (114, 114, 114))
    frame.paste(
        image.convert("RGB").resize((a, b), Image.Resampling.BILINEAR), (left, top)
    )
    x = np.ascontiguousarray(
        np.asarray(frame).transpose(2, 0, 1)[None], dtype=np.float32
    )
    x *= np.float32(1 / 255)
    output = runtime.run(["output0"], {"images": x})[0]
    if (
        output.shape != (1, 5, sum((size // s) ** 2 for s in (8, 16, 32)))
        or not np.isfinite(output).all()
    ):
        raise ValueError("Invalid detector output")
    scores = output[0, 4]
    boxes = (output[0, :4].T - [left, top, 0, 0]) / [a, b, a, b]
    results = []
    for i in np.argsort(-scores):
        if scores[i] <= threshold or len(results) == max_detections:
            break
        cx, cy, bw, bh = boxes[i]
        box = [
            max(0.0, cx - bw / 2) * w,
            max(0.0, cy - bh / 2) * h,
            min(1.0, cx + bw / 2) * w,
            min(1.0, cy + bh / 2) * h,
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if all(overlap(box, prev["xyxy"]) <= 0.45 for prev in results):
            results.append({"score": float(scores[i]), "xyxy": box})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--family", choices=FAMILIES, default="cmu")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--precision", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    if args.size not in FAMILIES[args.family]:
        parser.error(f"Choose --size from {FAMILIES[args.family]} for {args.family}")
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source)
        results = detect(session(args.size, args.precision, family=args.family), image, args.threshold)
        print(
            json.dumps(
                {"width": image.width, "height": image.height, "plates": results}
            )
        )
