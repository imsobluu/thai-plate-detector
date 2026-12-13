import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from detect import (
    NMS_IOU,
    ROOT,
    detect,
    filter_candidates,
    letterbox,
    overlap,
    session,
)


def _reference_nms(output, width, height, size, *, threshold=0.05, max_detections=3):
    """Independent scalar reference decoder/NMS matching original detect.py exactly."""
    scale = size / max(width, height)
    a, b = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - a) // 2, (size - b) // 2
    scores = output[0, 4]
    boxes = (output[0, :4].T - [left, top, 0, 0]) / [a, b, a, b]
    results = []
    for i in np.argsort(-scores):
        if scores[i] <= threshold or len(results) == max_detections:
            break
        cx, cy, bw, bh = boxes[i]
        box = [
            float(max(0.0, cx - bw / 2) * width),
            float(max(0.0, cy - bh / 2) * height),
            float(min(1.0, cx + bw / 2) * width),
            float(min(1.0, cy + bh / 2) * height),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if all(overlap(box, prev["xyxy"]) <= NMS_IOU for prev in results):
            results.append({"score": float(scores[i]), "xyxy": box})
    return results


class Tests(unittest.TestCase):
    def test_models(self):
        for side in (256, 320):
            for kind in ("int8", "fp32"):
                with self.subTest(side=side, kind=kind):
                    model = session(side, kind)
                    self.assertEqual(model.get_inputs()[0].shape, [1, 3, side, side])
                    self.assertEqual(detect(model, Image.new("RGB", (400, 300)), 1), [])

    def test_vrp(self):
        for side in (256, 320, 480, 640):
            for precision in ("fp32", "int8"):
                runtime = session(side, precision, family="vrp")
                self.assertEqual(runtime.get_inputs()[0].shape, [1, 3, side, side])
                for size in ((210, 450), (450, 210)):
                    self.assertEqual(detect(runtime, Image.new("RGB", size), 1), [])
        for family, side in [("cmu", 480), ("other", 256), ("vrp", 384)]:
            with self.assertRaises(ValueError):
                session(side, family=family)

    def test_letterbox_and_suppression(self):
        raw = np.zeros((1, 5, 1344), dtype=np.float32)
        raw[0, :, :2] = [[128, 128], [128, 128], [128, 128], [64, 64], [0.9, 0.8]]
        model = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(shape=(1, 3, 256, 256))],
            run=lambda *args: [raw],
        )
        result = detect(model, Image.new("RGB", (512, 256)))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["xyxy"], [128.0, 64.0, 384.0, 192.0])

    def test_evaluation_extends_default_prefix(self):
        raw = np.zeros((1, 5, 2100), dtype=np.float32)
        raw[0, :, :4] = [
            [160] * 4,
            [40, 120, 200, 280],
            [80] * 4,
            [40] * 4,
            [0.9, 0.8, 0.7, 0.6],
        ]
        model = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(shape=(1, 3, 320, 320))],
            run=lambda *args: [raw],
        )
        image = Image.new("RGB", (320, 640))
        ranked = detect(model, image, threshold=0, max_detections=100)
        self.assertEqual(len(ranked), 4)
        self.assertEqual(ranked[0]["xyxy"], [80, 40, 240, 120])
        self.assertEqual(detect(model, image), ranked[:3])
        for limit in (0, -1, 101, 1.5):
            with self.assertRaises(ValueError):
                detect(model, image, max_detections=limit)

    def test_letterbox_geometry_and_padding(self):
        # Wide 512x256 into 256x256 -> active region 256x128 centered at (0, 64)
        x, geom = letterbox(Image.new("RGB", (512, 256), (255, 0, 0)), 256)
        self.assertEqual(geom, (512, 256, 256, 128, 0, 64))
        self.assertEqual(x.shape, (1, 3, 256, 256))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags["C_CONTIGUOUS"])
        pad = np.float32(114) * np.float32(1 / 255)
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), float(pad), places=6)
        self.assertAlmostEqual(float(x[0, 0, 64, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(x[0, 1, 64, 0]), 0.0, places=6)

        # Tall grayscale image converts to RGB cleanly
        x_tall, geom_tall = letterbox(Image.new("L", (256, 512), 200), 320)
        self.assertEqual(geom_tall, (256, 512, 160, 320, 80, 0))
        self.assertEqual(x_tall.shape, (1, 3, 320, 320))
        self.assertAlmostEqual(float(x_tall[0, 2, 0, 0]), float(pad), places=6)

    def test_filter_candidates_parity_with_reference_nms(self):
        for size in (256, 320, 480, 640):
            anchors = sum((size // s) ** 2 for s in (8, 16, 32))
            raw = np.zeros((1, 5, anchors), dtype=np.float32)
            entries = [
                (size * 0.50, size * 0.50, size * 0.20, size * 0.10, 0.92),
                # Suppressed duplicate (IoU > 0.45)
                (size * 0.51, size * 0.50, size * 0.20, size * 0.10, 0.87),
                # Edge-clamped box
                (size * 0.97, size * 0.08, size * 0.14, size * 0.12, 0.71),
                # Out-of-frame zero-area box -> discarded
                (-30.0, size * 0.50, 10.0, 10.0, 0.85),
                # Exact threshold boundary (0.05) -> excluded by strict >
                (size * 0.20, size * 0.80, size * 0.10, size * 0.08, 0.05),
                # Just above threshold
                (size * 0.20, size * 0.20, size * 0.12, size * 0.08, 0.051),
                # Fourth valid box
                (size * 0.80, size * 0.80, size * 0.12, size * 0.08, 0.06),
            ]
            for idx, entry in enumerate(entries):
                raw[0, :, idx] = entry
            stub = SimpleNamespace(
                get_inputs=lambda s=size: [SimpleNamespace(shape=(1, 3, s, s))],
                run=lambda *args, out=raw: [out],
            )
            for dims in ((640, 360), (360, 640), (640, 640)):
                im = Image.new("RGB", dims, (40, 60, 80))
                for max_det in (1, 3, 100):
                    with self.subTest(size=size, dims=dims, max_det=max_det):
                        expected = _reference_nms(
                            raw, dims[0], dims[1], size, threshold=0.05, max_detections=max_det
                        )
                        actual = detect(stub, im, threshold=0.05, max_detections=max_det)
                        self.assertEqual(len(actual), len(expected))
                        for exp, got in zip(expected, actual):
                            self.assertAlmostEqual(got["score"], exp["score"], places=12)
                            for ec, gc in zip(exp["xyxy"], got["xyxy"]):
                                self.assertAlmostEqual(gc, ec, places=12)

        # Validation guards on filter_candidates
        empty = np.zeros((1, 5, 1344), dtype=np.float32)
        for bad_kwargs in (
            {"threshold": -0.1},
            {"threshold": 1.1},
            {"max_detections": 0},
            {"max_detections": 101},
            {"nms_iou": -0.01},
            {"nms_iou": 1.01},
        ):
            with self.assertRaises(ValueError):
                filter_candidates(empty, 100, 100, 256, **bad_kwargs)
        with self.assertRaises(ValueError):
            filter_candidates(np.zeros((1, 5, 10), dtype=np.float32), 100, 100, 256)
        bad = empty.copy()
        bad[0, 4, 0] = np.nan
        with self.assertRaises(ValueError):
            filter_candidates(bad, 100, 100, 256)

    def test_tied_scores_preserve_original_argsort_order(self):
        # 1344 anchors (size=256) with tied scores at indices [1, 11, 202, 343, 819]
        # and distinct non-overlapping boxes: default detect() must preserve complete
        # np.argsort(-scores) order before threshold/area filtering, while
        # stable_sort=True preserves ascending anchor index order.
        raw = np.zeros((1, 5, 1344), dtype=np.float32)
        tied_indices = [1, 11, 202, 343, 819]
        distinct_centers = [
            (24.0, 24.0),
            (72.0, 24.0),
            (120.0, 24.0),
            (168.0, 24.0),
            (216.0, 24.0),
        ]
        for idx, (cx, cy) in zip(tied_indices, distinct_centers):
            raw[0, :, idx] = [cx, cy, 16.0, 16.0, 0.5]
        # NumPy can order tied scores differently across CPU architectures.
        default_order = [int(i) for i in np.argsort(-raw[0, 4])[: len(tied_indices)]]

        stub = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(shape=(1, 3, 256, 256))],
            run=lambda *args: [raw],
        )
        im = Image.new("RGB", (256, 256))
        for thr, max_det in ((0.05, 3), (0.05, 100), (0.0, 100)):
            with self.subTest(threshold=thr, max_detections=max_det):
                expected = _reference_nms(
                    raw, 256, 256, 256, threshold=thr, max_detections=max_det
                )
                actual = detect(stub, im, threshold=thr, max_detections=max_det)
                self.assertEqual(actual, expected)

        # Prefix invariant across thresholds still holds because full argsort is unchanged
        top = detect(stub, im, threshold=0.05, max_detections=3)
        ranked = detect(stub, im, threshold=0.0, max_detections=100)
        self.assertEqual(top, [b for b in ranked[:3] if b["score"] > 0.05])

        # Explicit stable_sort=True keeps ascending anchor order [1, 11, 202, 343, 819]
        _, stable_boxes = filter_candidates(
            raw, 256, 256, 256, threshold=0.0, max_detections=100, stable_sort=True
        )
        self.assertEqual(
            [float(b[0]) for b in stable_boxes],
            [cx - 8.0 for cx, _ in distinct_centers],
        )
        expected_x = dict(zip(tied_indices, (cx - 8.0 for cx, _ in distinct_centers)))
        self.assertEqual(
            [r["xyxy"][0] for r in ranked],
            [expected_x[i] for i in default_order],
        )

    def test_real_session_prefix_and_helper_parity(self):
        im = Image.new("RGB", (640, 400), (90, 100, 110))
        draw = ImageDraw.Draw(im)
        draw.rectangle(
            [160, 140, 480, 260], fill=(240, 240, 240), outline=(20, 20, 20), width=4
        )
        for family, size in (("cmu", 320), ("vrp", 256)):
            with self.subTest(family=family, size=size):
                rt = session(size, "int8", family=family)
                x, geom = letterbox(im, size)
                raw = rt.run(["output0"], {"images": x})[0]
                scores, boxes = filter_candidates(
                    raw,
                    geom[0],
                    geom[1],
                    size,
                    threshold=0.0,
                    max_detections=100,
                    geometry=geom,
                )
                via_helpers = [
                    {"score": float(s), "xyxy": [float(c) for c in b]}
                    for s, b in zip(scores, boxes)
                ]
                ranked = detect(rt, im, threshold=0.0, max_detections=100)
                top = detect(rt, im, threshold=0.05, max_detections=3)
                self.assertEqual(ranked, via_helpers)
                self.assertEqual(top, [b for b in ranked[:3] if b["score"] > 0.05])
                self.assertEqual(
                    ranked,
                    _reference_nms(
                        raw, im.width, im.height, size, threshold=0.0, max_detections=100
                    ),
                )

    def test_standalone_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.jpg"
            Image.new("RGB", (320, 240), (120, 130, 140)).save(img_path, format="JPEG")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "detect.py"), str(img_path), "--threshold", "1"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload, {"width": 320, "height": 240, "plates": []})
