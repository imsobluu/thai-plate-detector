import json
import tempfile
import unittest
from pathlib import Path

from evaluation.summarize_vrp_reference import operating_point, read_records


class PooledResults(unittest.TestCase):
    def test_require_exact_coverage_and_resource_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row = {
                "model": "rtdetr",
                "ms": 3.0,
                "limits": ["50000 100000", "536870912", "0"],
            }

            def write(k, i):
                (root / f"rtdetr-{k}.jsonl").write_text(
                    json.dumps({**row, "index": i}) + "\n"
                )

            write(0, 1)
            with self.assertRaises(ValueError):
                read_records(root, "rtdetr", 2)
            write(1, 1)
            with self.assertRaises(ValueError):
                read_records(root, "rtdetr", 2)
            write(1, 0)
            ordered, n = read_records(root, "rtdetr", 2)
            self.assertEqual([r["index"] for r in ordered], [0, 1])
            self.assertEqual(n, 2)
            row["limits"][2] = "1024"
            write(1, 0)
            with self.assertRaises(ValueError):
                read_records(root, "rtdetr", 2)

    def test_score_cutoff_duplicates_and_rank_limit(self):
        a, b = [0, 0, 10, 10], [50, 50, 70, 70]
        rows = [
            (
                [a, b],
                [
                    {"xyxy": box, "score": score}
                    for box, score in [(a, 0.5), (a, 0.2), (a, 0.1), (b, 0.09)]
                ],
            )
        ]
        low = operating_point(rows, 0.05)
        high = operating_point(rows, 0.20)
        self.assertEqual((low["tp"], low["fp"], low["fn"]), (1, 2, 1))
        self.assertEqual((high["tp"], high["fp"], high["fn"]), (1, 0, 1))

    def test_published_reference(self):
        from evaluation import RESULTS_DIR
        from evaluation.compare_reference import REFERENCE
        from evaluation.vrp_reference import VRP_SHA

        report = json.loads((RESULTS_DIR / "vrp-reference.json").read_text())
        prior = json.loads((RESULTS_DIR / "vrp-test.json").read_text())
        self.assertEqual(report["archive_sha256"], VRP_SHA)
        models = report["models"]
        self.assertEqual(
            set(models), {"rtdetr", *(k for k in prior if k.endswith("-int8"))}
        )
        self.assertEqual(models["rtdetr"]["sha256"], REFERENCE)
        for key, row in models.items():
            metrics = row["metrics"]
            self.assertEqual((metrics["images"], metrics["plates"]), (882, 902))
            if key != "rtdetr":
                for field in ("tp", "fp", "fn", "map50", "map50_95"):
                    self.assertAlmostEqual(metrics[field], prior[key][field])
            for m in [metrics, row["score_above_020"]]:
                self.assertEqual(m["tp"] + m["fn"], 902)
                self.assertAlmostEqual(m["precision"], m["tp"] / (m["tp"] + m["fp"]))
                self.assertAlmostEqual(m["recall"], m["tp"] / 902)
                self.assertAlmostEqual(
                    m["f1"], 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])
                )
