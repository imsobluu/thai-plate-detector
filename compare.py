"""Container worker for the plate-detector comparison. See run_comparison.sh."""

import argparse
import hashlib
import io
import json
import platform
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from accuracy import metrics
from benchmark import label
from detect import ROOT, detect, session

# Visually selected before scoring, indexed by sorted COCO128 JPEG path.
# Exclude roads, motor vehicles and uncertain distant backgrounds.
NEGATIVES = (
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    10,
    11,
    12,
    14,
    15,
    17,
    18,
    21,
    22,
    24,
    25,
    26,
    27,
    28,
    29,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    45,
    46,
    47,
    48,
    50,
    51,
    53,
    55,
    56,
    57,
    58,
    60,
    63,
    64,
    65,
    66,
    67,
    68,
    69,
    71,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    83,
    85,
    86,
    87,
    88,
    89,
    90,
    91,
    92,
    94,
    96,
    97,
    99,
    101,
    102,
    103,
    104,
    105,
    107,
    108,
    109,
    110,
    111,
    112,
    113,
    114,
    115,
    116,
    117,
    118,
    119,
    120,
    123,
    124,
    126,
)
CHECKS = {
    "256.onnx": "938a34ce868da69432fd5a872f24337b86e3dc8753426e16ae18163f615c2a2c",
    "384.onnx": "888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
    "coco128.zip": "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path):
    if digest(path) != CHECKS[path.name]:
        raise ValueError(f"Unexpected digest for {path.name}")
    return path


def baseline(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    for pool in ("inter", "intra"):
        options.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    return ort.InferenceSession(
        checked(path).read_bytes(), options, providers=["CPUExecutionProvider"]
    )


class Timer:
    def __init__(self, model):
        self.model = model
        self.get_inputs = model.get_inputs

    def run(self, names, inputs):
        start = time.perf_counter_ns()
        outputs = self.model.run(names, inputs)
        self.ms = (time.perf_counter_ns() - start) / 1e6
        return outputs


def end_to_end(runtime, image, threshold=0.05, *, max_detections=3):
    # Open Image Models YOLOv9 has baked-in NMS at 0.45 and a 0.001 floor.
    side = runtime.get_inputs()[0].shape[2]
    w, h = image.size
    scale = side / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - a) // 2, (side - b) // 2
    frame = Image.new("RGB", (side, side), (114, 114, 114))
    frame.paste(image.convert("RGB").resize((a, b), Image.Resampling.BILINEAR), (x, y))
    tensor = np.ascontiguousarray(
        np.asarray(frame).transpose(2, 0, 1)[None], dtype=np.float32
    )
    tensor *= np.float32(1 / 255)
    rows = runtime.run(["output0"], {"images": tensor})[0]
    if rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all():
        raise ValueError("Invalid YOLOv9 output")
    result = []
    for _, l, t, r, bottom, _, score in rows[np.argsort(-rows[:, 6])]:
        if score <= threshold or len(result) >= max_detections:
            break
        box = [
            max(0.0, (float(l) - x) * w / a),
            max(0.0, (float(t) - y) * h / b),
            min(w, (float(r) - x) * w / a),
            min(h, (float(bottom) - y) * h / b),
        ]
        if box[0] < box[2] and box[1] < box[3]:
            result.append({"xyxy": box, "score": float(score)})
    return result


def jpeg(z, name):
    return Image.open(io.BytesIO(z.read(name)))


def annotations(z, name):
    lines = (
        z.read(name.replace("/images/", "/labels/")[:-4] + ".txt").decode().splitlines()
    )
    return [label(line, 640, 640) for line in lines if line.strip()]


def masked(im, truth):
    image = im.convert("RGB")
    draw = ImageDraw.Draw(image)
    for l, t, r, b in truth:
        draw.rectangle(
            (int(l) - 8, int(t) - 8, int(r) + 8, int(b) + 8), fill=(114, 114, 114)
        )
    return image


def negatives(counts):
    return {
        "images": len(counts),
        "false_boxes": sum(counts),
        "images_with_boxes": sum(n > 0 for n in counts),
        "fppi": sum(counts) / len(counts),
    }


def evaluate(data, key, full):
    size, precision = key.split("-")
    if precision == "v9":
        path = data / f"{size}.onnx"
        runtime = Timer(baseline(path))
        predict = end_to_end
    else:
        path = ROOT / "models" / f"plate-{key}.onnx"
        runtime = Timer(session(int(size), precision))
        predict = detect
    report = {
        "model": key,
        "sha256": digest(path),
        "platform": [
            platform.machine(),
            platform.release(),
            platform.python_version(),
            ort.__version__,
        ],
    }
    times = []
    with zipfile.ZipFile(data / "cmu.zip") as z:
        names = sorted(
            n for n in z.namelist() if "/images/" in n and n.endswith(".jpg")
        )
        warm = [n for n in names if n.startswith("train/")][:3]
        valid = [n for n in names if n.startswith("valid/")]
        test = [n for n in names if n.startswith("test/")]
        if (len(warm), len(valid), len(test)) != (3, 52, 7):
            raise ValueError("Expected CMU v1")
        for files in (valid, test):
            for i, n in enumerate(warm + files):
                start = time.perf_counter_ns()
                with jpeg(z, n) as im:
                    predict(runtime, im)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= len(warm):
                    times.append([runtime.ms, elapsed])
        report["timings_ms"] = times
        report["peak_rss_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        if full:
            counts = []
            for split, files in (("valid", valid), ("test", test)):
                rows = []
                for n in files:
                    truth = annotations(z, n)
                    with jpeg(z, n) as im:
                        if im.size != (640, 640) or not truth:
                            raise ValueError("Unexpected CMU image")
                        rows.append(
                            (truth, predict(runtime, im, 0.001, max_detections=100))
                        )
                        counts.append(len(predict(runtime, masked(im, truth))))
                report[split] = metrics(rows)
            report["masked"] = negatives(counts)
    if full:
        with zipfile.ZipFile(checked(data / "coco128.zip")) as z:
            files = sorted(
                n for n in z.namelist() if "/images/" in n and n.endswith(".jpg")
            )
            report["background"] = negatives(
                [len(predict(runtime, jpeg(z, files[i]))) for i in NEGATIVES]
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(Path("/data"), args.model, args.full), allow_nan=False))
