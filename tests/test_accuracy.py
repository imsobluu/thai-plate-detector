"""Optional evaluator checks. Install pycocotools to run these tests."""

import importlib.util
import unittest

if importlib.util.find_spec("pycocotools"):
    from evaluation.accuracy import metrics


def prediction(score, x=0):
    return {"score": score, "xyxy": [x, 0, x + 10, 10]}


@unittest.skipUnless(importlib.util.find_spec("pycocotools"), "requires pycocotools")
class AccuracyTests(unittest.TestCase):
    target = (0, 0, 10, 10)

    def test_low_score_counts_only_for_ranked_ap(self):
        s = metrics([([self.target], [prediction(0.05)])])
        self.assertEqual((s["tp"], s["fp"], s["fn"]), (0, 0, 1))
        self.assertAlmostEqual(s["map50_95"], 1)
        self.assertEqual(s["recall"], 0)

    def test_duplicate_and_empty_scene(self):
        s = metrics(
            [
                ([self.target], [prediction(0.9), prediction(0.8)]),
                ([], [prediction(0.7)]),
                ([self.target], []),
            ]
        )
        self.assertEqual((s["tp"], s["fp"], s["fn"]), (1, 2, 1))
        self.assertAlmostEqual(s["precision"], 1 / 3)
        self.assertAlmostEqual(s["recall"], 0.5)
        self.assertAlmostEqual(s["f1"], 0.4)
        self.assertAlmostEqual(s["map50"], 51 / 101)

    def test_iou_and_top_three(self):
        s = metrics([([self.target], [prediction(0.9, 2)])])
        self.assertAlmostEqual(s["map50"], 1)
        self.assertEqual(s["map75"], 0)
        s = metrics(
            [
                (
                    [self.target],
                    [
                        prediction(0.9, 20),
                        prediction(0.8, 40),
                        prediction(0.7, 60),
                        prediction(0.6),
                    ],
                )
            ]
        )
        self.assertEqual((s["tp"], s["fp"], s["fn"]), (0, 3, 1))
        self.assertAlmostEqual(s["map50"], 0.25)

    def test_empty_predictions(self):
        s = metrics([([self.target], [])])
        self.assertEqual((s["f1"], s["map50_95"], s["ar100"]), (0, 0, 0))
        with self.assertRaises(ValueError):
            metrics([([], [])])
