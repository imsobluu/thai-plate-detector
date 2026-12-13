"""Check published artifacts without downloading datasets or third-party models."""

import json
import unittest
from pathlib import Path

from plot_comparison import chart, recall_chart
from summarize_comparison import ORDER, summarize

ROOT = Path(__file__).resolve().parent


def report(key):
    return json.loads((ROOT / "benchmarks" / f"{key}.json").read_text())


class ReleaseTests(unittest.TestCase):
    def test_vrp_exports(self):
        public = report("vrp-test")
        field = report("vrp-lh")["models"]
        self.assertEqual(set(public), set(field))
        self.assertEqual(len(public), 8)
        manifest = dict(
            line.split()[::-1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
        for key, row in public.items():
            with self.subTest(model=key):
                self.assertEqual(row["sha256"], manifest[f"models/{key}.onnx"])
                self.assertEqual(row["sha256"], field[key]["sha256"])
                self.assertEqual(row["images"], 882)
                self.assertEqual(row["tp"] + row["fn"], 902)
                self.assertAlmostEqual(row["recall"], row["tp"] / 902)
                self.assertEqual(field[key]["timing"]["memory"], 512 * 1024**2)
                for split in ("validation", "test"):
                    entry = field[key][split]
                    total = entry.get("same_nonempty", entry.get("same_readable"))
                    total += entry.get("changed_nonempty", entry.get("changed"))
                    self.assertEqual(total + entry["lost"], 12)

    def test_common_exports(self):
        comparison = report("comparison")["models"]
        accuracy = report("accuracy")["models"]
        transfer = report("transfer")
        self.assertEqual(set(comparison), set(ORDER))
        self.assertEqual(set(transfer), set(ORDER))
        for key, row in comparison.items():
            with self.subTest(key=key):
                a, b = row["timings_ms"]
                self.assertEqual((len(a), len(b)), (59, 59))
                for k, v in summarize(a + b).items():
                    self.assertEqual(row[k], v)
                for split, count in [("valid", 52), ("test", 7)]:
                    self.assertEqual(row[split]["plates"], count)
                    if key in accuracy:
                        for field in ("tp", "fp", "fn"):
                            self.assertEqual(
                                row[split][field], accuracy[key][split][field]
                            )
                self.assertEqual(transfer[key]["plates"], 902)
                for group in ("background", "masked"):
                    r = row[group]
                    self.assertAlmostEqual(r["fppi"], r["false_boxes"] / r["images"])

    def test_packaging_and_compute(self):
        package = report("packaging")
        self.assertTrue(package["all_ok"])
        for key, row in report("complexity")["models"].items():
            with self.subTest(key=key):
                record = package["models"][key]
                self.assertTrue(
                    record["graph_identical"] and record["exact_byte_match"]
                )
                self.assertEqual(record["packaged_sha256"], row["sha256"])
                for dataset in ("comparison", "accuracy"):
                    self.assertEqual(
                        row["sha256"], report(dataset)["models"][key]["sha256"]
                    )

    def test_fixed_cutoff_parity(self):
        external = report("external")["models"]
        for k, r in report("accuracy")["models"].items():
            for f in ("images", "plates", "tp", "fp", "fn"):
                self.assertEqual(report("transfer")[k][f], external[k]["vrp"][f])
                for split in ("valid", "test"):
                    self.assertEqual(r[split][f], external[k]["cmu"][split][f])
        self.assertEqual(
            report("audit")["leakage_audit"]["cmu_vs_external"]["cmu_test_vs_au"][
                "shared_source_stems"
            ],
            7,
        )

    def test_figures_match_reports(self):
        models = report("comparison")["models"]
        self.assertEqual(chart(models), (ROOT / "docs/comparison.svg").read_text())
        self.assertEqual(
            recall_chart(models, report("transfer")),
            (ROOT / "docs/recall.svg").read_text(),
        )
