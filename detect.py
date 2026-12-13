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
NMS_IOU = 0.45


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


def letterbox(image, size):
    """Build a float32 NCHW letterboxed tensor and ``(w, h, a, b, left, top)`` geometry."""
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
    return x, (w, h, a, b, left, top)


def filter_candidates(
    output,
    width,
    height,
    size,
    *,
    threshold=0.05,
    max_detections=3,
    nms_iou=NMS_IOU,
    geometry=None,
    stable_sort=False,
):
    """Vectorized box decoding, clamping, score filtering, and greedy IoU NMS.

    By default (``stable_sort=False``), sorts the complete anchor score array
    with ``np.argsort(-scores)`` before threshold and positive-area filtering
    to match the original ``detect.py`` loop identically (including tie order).
    Pass ``stable_sort=True`` only when historical stable tie-breaking parity
    (such as published ``vrp-curves.json`` reports) is explicitly needed.
    """
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    if not 0 <= nms_iou <= 1:
        raise ValueError("Expected an NMS IoU threshold in [0, 1]")
    expected_anchors = sum((size // s) ** 2 for s in (8, 16, 32))
    if output.shape != (1, 5, expected_anchors) or not np.isfinite(output).all():
        raise ValueError("Invalid detector output")

    if geometry is None:
        scale = size / max(width, height)
        a, b = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (size - a) // 2, (size - b) // 2
    else:
        width, height, a, b, left, top = geometry

    scores = output[0, 4]
    if stable_sort:
        active = np.flatnonzero(scores > threshold)
    else:
        full_order = np.argsort(-scores)
        active = full_order[scores[full_order] > threshold]
    if active.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = scores[active]
    raw = output[0, :4][:, active].T
    offset = np.array([left, top, 0.0, 0.0], dtype=np.float64)
    denom = np.array([a, b, a, b], dtype=np.float64)
    boxes = (raw - offset) / denom

    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = np.maximum(0.0, cx - bw / 2.0) * width
    y1 = np.maximum(0.0, cy - bh / 2.0) * height
    x2 = np.minimum(1.0, cx + bw / 2.0) * width
    y2 = np.minimum(1.0, cy + bh / 2.0) * height

    pos = (x2 > x1) & (y2 > y1)
    if not np.any(pos):
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = sub_scores[pos]
    x1, y1, x2, y2 = x1[pos], y1[pos], x2[pos], y2[pos]
    if stable_sort:
        order = np.argsort(-sub_scores, kind="stable")
    else:
        order = np.arange(sub_scores.size, dtype=np.intp)
    areas = (x2 - x1) * (y2 - y1)

    kept = []
    while order.size > 0 and len(kept) < max_detections:
        i = int(order[0])
        kept.append(i)
        if order.size == 1 or len(kept) == max_detections:
            break
        rest = order[1:]
        iw = np.maximum(
            0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        )
        ih = np.maximum(
            0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        )
        inter = iw * ih
        iou = inter / np.maximum(1e-12, areas[i] + areas[rest] - inter)
        order = rest[iou <= nms_iou]

    k = np.asarray(kept, dtype=np.intp)
    return (
        sub_scores[k].astype(np.float64),
        np.stack([x1[k], y1[k], x2[k], y2[k]], axis=1),
    )


def detect(runtime, image, threshold=0.05, *, max_detections=3):
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    size = runtime.get_inputs()[0].shape[2]
    x, geometry = letterbox(image, size)
    output = runtime.run(["output0"], {"images": x})[0]
    scores, boxes = filter_candidates(
        output,
        geometry[0],
        geometry[1],
        size,
        threshold=threshold,
        max_detections=max_detections,
        geometry=geometry,
    )
    return [
        {"score": float(score), "xyxy": [float(c) for c in box]}
        for score, box in zip(scores, boxes)
    ]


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
