import json
import unittest
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from evaluation import RESULTS_DIR, ROOT
from evaluation.compare_reference import Replay, rtdetr
from evaluation.plots.plot_reference import render
from evaluation.summarize_reference import validate


class FakeModel:
    calls = 0

    def get_inputs(self):
        return []

    def run(self, names, inputs):
        self.calls += 1
        scores = np.full((1, 300, 1), -8, dtype=np.float32)
        scores[0, :4, 0] = [4, 3, 2, 1]
        boxes = np.full((1, 300, 4), 0.5, dtype=np.float32)
        return scores, boxes


class ReferenceTests(unittest.TestCase):
    def test_reference_replay_and_no_nms(self):
        model = FakeModel()
        runtime = Replay(model)
        image = Image.new("RGB", (640, 640))
        boxes = rtdetr(runtime, image)
        self.assertEqual(len(boxes), 3)
        self.assertEqual(boxes[0]["xyxy"], [160, 160, 480, 480])
        self.assertEqual(len(rtdetr(runtime, image, 0, 100)), 100)
        self.assertEqual(model.calls, 1)
        runtime.last[0][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            rtdetr(runtime, image)

    def test_reference_scales_original_axes_independently(self):
        class CheckShape(FakeModel):
            def run(self, names, inputs):
                assert inputs["pixel_values"].shape == (1, 3, 640, 640)
                return super().run(names, inputs)

        for w, h in [(472, 303), (303, 472), (1280, 720)]:
            boxes = rtdetr(CheckShape(), Image.new("L", (w, h)))
            self.assertEqual(
                boxes[0]["xyxy"], [w // 4, h // 4, (3 * w + 3) // 4, (3 * h + 3) // 4]
            )

    def test_report(self):
        models = json.loads((RESULTS_DIR / "reference.json").read_text())["models"]
        validate(models)
        chart = render(models)
        ElementTree.fromstring(chart)
        self.assertEqual(chart, (ROOT / "docs/reference.svg").read_text())
        previous = json.loads((RESULTS_DIR / "accuracy.json").read_text())["models"]
        for key, result in previous.items():
            for field in ("tp", "fp", "fn"):
                self.assertEqual(
                    models["cmu-" + key]["metrics"][field], result["valid"][field]
                )
        models["rtdetr"]["swap_bytes"] = 42
        with self.assertRaises(ValueError):
            validate(models)
        chart = render(models)
        ElementTree.fromstring(chart)
        self.assertEqual(chart, (ROOT / "docs/reference.svg").read_text())
