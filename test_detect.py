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
