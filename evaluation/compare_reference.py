"""Compare all exports and the optional portable RT-DETR reference on CMU validation."""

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
from PIL import Image

from detect import ROOT, detect, session
from evaluation.benchmark import label

REFERENCE = "401b980c7f49a8dda0c34158dacffd4d77c90be4825b3874fbc72a09ee0e7d5f"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    if digest(path) != REFERENCE:
        raise ValueError("Expected the portable FP32 ORT reference")
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    o.enable_cpu_mem_arena = False
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    for pool in ("inter", "intra"):
        o.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    o.add_session_config_entry("session.use_ort_model_bytes_directly", "1")
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def rtdetr(rt, im, threshold=0.05, max_detections=3):
    w, h = im.size
    rgb = im.convert("RGB")
    if rgb.size != (640, 640):
        rgb = rgb.resize((640, 640), Image.Resampling.BILINEAR)
    x = np.ascontiguousarray(
        np.asarray(rgb).transpose(2, 0, 1)[None], dtype=np.float32
    )
    x *= np.float32(1 / 255)
    logits, boxes = rt.run(["logits", "pred_boxes"], {"pixel_values": x})
    if (
        logits.shape != (1, 300, 1)
        or boxes.shape != (1, 300, 4)
        or not (np.isfinite(logits).all() and np.isfinite(boxes).all())
    ):
        raise ValueError("Invalid RT-DETR output")
    scores = 1 / (1 + np.exp(-logits.ravel()))
    out = []
    for i in np.argsort(-scores):
        if scores[i] <= threshold or len(out) == max_detections:
            break
        center, size = boxes[0, i].reshape(2, 2)
        bounds = np.asarray((w, h), dtype=np.float32)
        lo = np.floor((center - size / 2) * bounds).clip(0, bounds)
        hi = np.ceil((center + size / 2) * bounds).clip(0, bounds)
        if (hi > lo).all():
            out.append(
                {
                    "score": float(scores[i]),
                    "xyxy": np.concatenate((lo, hi)).astype(int).tolist(),
                }
            )
    return out


class Replay:
    """Re-use the most recent graph output for untimed COCO postprocessing."""

    def __init__(self, rt):
        self.rt = rt
        self.get_inputs = rt.get_inputs
        self.last = None

    def run(self, names, inputs):
        if self.last is None:
            self.last = self.rt.run(names, inputs)
        return self.last


def measure(key, archive, model):
    cpu, memory, swap = [
        Path("/sys/fs/cgroup", k).read_text().strip()
        for k in ("cpu.max", "memory.max", "memory.swap.max")
    ]
    if (cpu, memory, swap) != ("50000 100000", "536870912", "0"):
        raise RuntimeError("Need 0.5 CPU, 512 MiB and no swap")
    if key == "rtdetr":
        rt, fn = Replay(reference(model)), rtdetr
    else:
        family, side, precision = key.split("-")
        rt, fn = Replay(session(int(side), precision, family=family)), detect
        model = (
            ROOT
            / "models"
            / f"{'plate' if family == 'cmu' else 'vrp'}-{side}-{precision}.onnx"
        )
    times = []
    rows = []
    with zipfile.ZipFile(archive) as z:
        files = sorted(
            n
            for n in z.namelist()
            if n.startswith("valid/images/") and n.endswith(".jpg")
        )
        if len(files) != 52:
            raise ValueError("Expected 52 CMU validation images")
        for idx, n in enumerate(files[:2] + files):
            raw = z.read(n)
            rt.last = None
            start = time.perf_counter_ns()
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                top = fn(rt, im)
                dt = (time.perf_counter_ns() - start) / 1e6
                if idx < 2:
                    continue
                ranked = fn(rt, im, threshold=0.0, max_detections=100)
                if top != [b for b in ranked[:3] if b["score"] > 0.05]:
                    raise ValueError("Score prefix mismatch")
                truth = [
                    label(line, *im.size)
                    for line in z.read(n.replace("/images/", "/labels/")[:-4] + ".txt")
                    .decode()
                    .splitlines()
                    if line.strip()
                ]
                rows.append((truth, ranked))
                times.append(dt)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    del rt
    from evaluation.external import evaluate_metrics

    metrics = evaluate_metrics(rows)
    return {
        "model": key,
        "sha256": digest(model),
        "archive_sha256": digest(archive),
        "arch": platform.machine(),
        "runtime": ort.__version__,
        "cpu": cpu,
        "memory_bytes": int(memory),
        "swap_bytes": int(swap),
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_rss_mib": peak,
        "samples_ms": times,
        "metrics": metrics,
    }


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("key")
    p.add_argument("archive")
    p.add_argument("--reference", default="/reference.ort")
    args = p.parse_args(argv)
    print(json.dumps(measure(args.key, args.archive, args.reference), allow_nan=False))


if __name__ == "__main__":
    main()
