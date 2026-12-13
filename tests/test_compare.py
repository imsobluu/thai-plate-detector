"""No external downloads required."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from detect import letterbox
from evaluation.summarize_comparison import summarize

if importlib.util.find_spec("pycocotools"):
    from evaluation.compare import NEGATIVES, end_to_end, masked, negatives


class SummaryTests(unittest.TestCase):
    def test_two_complete_passes(self):
        pairs = [[1, 2]] * 59 + [[3, 4]] * 59
        result = summarize(pairs)
        self.assertEqual(result["graph_ms"]["mean"], 2)
        self.assertEqual(result["pipeline_ms"]["p95"], 4)
        for invalid in (pairs[:-1], [[2, 1]] * 118, [[float("nan"), 1]] * 118):
            with self.assertRaises(ValueError):
                summarize(invalid)


@unittest.skipUnless(importlib.util.find_spec("pycocotools"), "requires pycocotools")
class ComparisonTests(unittest.TestCase):
    def test_baseline_filters_and_reverses_padding(self):
        rows = np.array(
            [
                [0, 0, 0, 64, 64, 0, 0.04],
                [0, 32, 80, 96, 160, 0, 0.75],
                [0, 0, 0, 256, 256, 0, 0.8],
                [0, 0, 0, 12, 18, 0, 0.9],
            ]
        )
        seen = {}

        def fake_run(names, feeds):
            seen["names"] = names
            seen["images"] = feeds["images"]
            return [rows]

        runtime = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(shape=(1, 3, 256, 256))],
            run=fake_run,
        )
        im = Image.new("RGB", (512, 256), (12, 34, 56))
        boxes = end_to_end(runtime, im)
        expected_tensor, _ = letterbox(im, 256)
        self.assertTrue(np.array_equal(seen["images"], expected_tensor))
        self.assertEqual(
            [r["xyxy"] for r in boxes], [[0, 0, 512, 256], [64, 32, 192, 192]]
        )
        self.assertEqual(end_to_end(runtime, im, max_detections=1), boxes[:1])
        self.assertEqual(end_to_end(runtime, im, threshold=0.8), [])

    def test_masks_and_fppi(self):
        self.assertEqual(len(set(NEGATIVES)), 97)
        self.assertTrue(all(0 <= i < 128 for i in NEGATIVES))
        im = Image.new("RGB", (100, 100))
        out = masked(im, [[20, 20, 30, 30], [60, 60, 80, 80]])
        self.assertEqual(out.getpixel((12, 12)), (114,) * 3)
        self.assertEqual(out.getpixel((82, 82)), (114,) * 3)
        self.assertEqual(out.getpixel((50, 50)), (0,) * 3)
        result = negatives([3, 0, 0, 0])
        self.assertEqual(result["images_with_boxes"], 1)
        self.assertEqual(result["fppi"], 0.75)
