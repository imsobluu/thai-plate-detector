import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from detect import detect, session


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
