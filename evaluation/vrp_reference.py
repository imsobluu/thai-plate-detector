"""Collect per-image predictions for a deterministic partition of VRP v1 test."""

import argparse
import io
import json
import resource
import time
import zipfile
from pathlib import Path

from PIL import Image

from detect import detect, session
from evaluation.compare_reference import Replay, digest, reference, rtdetr

VRP_SHA = "8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026"


def limits():
    values = [
        Path("/sys/fs/cgroup", k).read_text().strip()
        for k in ("cpu.max", "memory.max", "memory.swap.max")
    ]
    if values != ["50000 100000", "536870912", "0"]:
        raise RuntimeError("Expected 0.5 CPU, 512 MiB and no swap")
    return values


def collect(archive, model, shard, count, portable):
    if not 0 <= shard < count <= 882 or digest(archive) != VRP_SHA:
        raise ValueError("Invalid shard or VRP test archive")
    caps = limits()
    if model == "rtdetr":
        rt, fn = Replay(reference(portable)), rtdetr
    else:
        rt, fn = Replay(session(int(model), "int8", family="vrp")), detect
    with zipfile.ZipFile(archive) as z:
        (member,) = [s for s in z.namelist() if s.endswith("_annotations.coco.json")]
        prefix = member.removesuffix("_annotations.coco.json")
        images = json.loads(z.read(member))["images"]
        indices = list(range(shard, len(images), count))
        for step, i in enumerate([0, 1] + indices):
            item = images[i]
            raw = z.read(prefix + item["file_name"])
            rt.last = None
            start = time.perf_counter_ns()
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                top = fn(rt, im)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if im.size != (item["width"], item["height"]):
                    raise ValueError("Dimension mismatch")
                if step < 2:
                    continue
                ranked = fn(rt, im, threshold=0.0, max_detections=100)
                if top != [b for b in ranked[:3] if b["score"] > 0.05]:
                    raise ValueError("Top three mismatch")
            print(
                json.dumps(
                    {
                        "model": model,
                        "index": i,
                        "ms": elapsed,
                        "limits": caps,
                        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "predictions": ranked,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("model", choices=["rtdetr", "256", "320", "480", "640"])
    p.add_argument("shard", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--archive", default="/vrp.zip")
    p.add_argument("--portable", default="/reference.ort")
    args = p.parse_args(argv)
    collect(args.archive, args.model, args.shard, args.count, args.portable)


if __name__ == "__main__":
    main()
