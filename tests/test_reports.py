"""Check published artifacts without downloading datasets or third-party models."""

import json
import unittest

from evaluation import BENCHMARKS_DIR, HISTORICAL_DIR, RESULTS_DIR, ROOT
from evaluation.plots.plot_comparison import chart, recall_chart
from evaluation.summarize_comparison import ORDER, summarize

HISTORICAL_REPORTS = frozenset(
    {
        "comparison.json",
        "precision.json",
        "results.json",
        "sensitivity.json",
        "transfer.json",
    }
)


def result_report(key):
    return json.loads((RESULTS_DIR / f"{key}.json").read_text())


def historical_report(key):
    return json.loads((HISTORICAL_DIR / f"{key}.json").read_text())


class ReleaseTests(unittest.TestCase):
    def test_benchmark_directory_layout(self):
        self.assertEqual(
            {p.name for p in HISTORICAL_DIR.glob("*.json")},
            HISTORICAL_REPORTS,
        )
        self.assertEqual(list(BENCHMARKS_DIR.glob("*.json")), [])
        self.assertFalse(any(BENCHMARKS_DIR.rglob("*vrp-lh*")))

    def test_vrp_exports(self):
        public = result_report("vrp-test")
        curves = result_report("vrp-curves")["models"]
        packaging = result_report("vrp-packaging")["models"]
        complexity = result_report("vrp-complexity")["models"]
        reference = result_report("reference")["models"]

        self.assertEqual(len(public), 8)
        self.assertEqual(set(public), set(curves))
        self.assertEqual(set(public), set(packaging))
        self.assertEqual(set(public), set(complexity))
        self.assertTrue(set(public).issubset(reference))

        manifest = dict(
            line.split()[::-1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
        for key, row in public.items():
            with self.subTest(model=key):
                digest = manifest[f"models/{key}.onnx"]
                self.assertEqual(row["sha256"], digest)
                self.assertEqual(curves[key]["sha256"], digest)
                self.assertEqual(packaging[key]["sha256"], digest)
                self.assertEqual(complexity[key]["sha256"], digest)
                self.assertEqual(reference[key]["sha256"], digest)

                self.assertEqual(row["images"], 882)
                self.assertEqual(row["plates"], 902)
                self.assertEqual(row["tp"] + row["fn"], 902)
                self.assertAlmostEqual(row["recall"], row["tp"] / 902)
                self.assertAlmostEqual(
                    row["precision"], row["tp"] / max(1, row["tp"] + row["fp"])
                )
                self.assertAlmostEqual(
                    row["f1"], 2 * row["tp"] / (2 * row["tp"] + row["fp"] + row["fn"])
                )
                self.assertTrue(row["coco_by_size_available"])
                by_size = row["coco_by_size"]
                self.assertEqual(
                    (
                        by_size["small"]["plates"],
                        by_size["medium"]["plates"],
                        by_size["large"]["plates"],
                    ),
                    (151, 707, 44),
                )
                self.assertLessEqual(row["map50_95"], row["map50"])
                self.assertEqual(
                    complexity[key]["bytes"],
                    (ROOT / "models" / f"{key}.onnx").stat().st_size,
                )

                at_05 = next(
                    s
                    for s in curves[key]["sweep"]
                    if abs(s["threshold"] - 0.05) <= 1e-12
                )
                for field in ("tp", "fp", "fn"):
                    self.assertEqual(at_05[field], row[field])

                ref_row = reference[key]
                self.assertEqual(ref_row["memory_bytes"], 512 * 1024**2)
                self.assertEqual(ref_row["swap_bytes"], 0)
                self.assertEqual(ref_row["cpu"], "50000 100000")
                self.assertGreater(ref_row["mean_ms"], 0.0)
                self.assertGreaterEqual(ref_row["p95_ms"], ref_row["mean_ms"])
                self.assertEqual(ref_row["metrics"]["images"], 52)
                self.assertEqual(ref_row["metrics"]["plates"], 52)
                self.assertEqual(
                    ref_row["metrics"]["tp"] + ref_row["metrics"]["fn"], 52
                )

    def test_common_exports(self):
        comparison = historical_report("comparison")["models"]
        accuracy = result_report("accuracy")["models"]
        transfer = historical_report("transfer")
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
        package = result_report("packaging")
        self.assertTrue(package["all_ok"])
        comparison = historical_report("comparison")["models"]
        accuracy = result_report("accuracy")["models"]
        reference = result_report("reference")["models"]
        for key, row in result_report("complexity")["models"].items():
            with self.subTest(key=key):
                record = package["models"][key]
                self.assertTrue(
                    record["graph_identical"] and record["exact_byte_match"]
                )
                self.assertEqual(record["packaged_sha256"], row["sha256"])
                self.assertEqual(row["sha256"], comparison[key]["sha256"])
                self.assertEqual(row["sha256"], accuracy[key]["sha256"])
                self.assertEqual(row["sha256"], reference[f"cmu-{key}"]["sha256"])

    def test_fixed_cutoff_parity(self):
        external = result_report("external")["models"]
        transfer = historical_report("transfer")
        for k, r in result_report("accuracy")["models"].items():
            for f in ("images", "plates", "tp", "fp", "fn"):
                self.assertEqual(transfer[k][f], external[k]["vrp"][f])
                for split in ("valid", "test"):
                    self.assertEqual(r[split][f], external[k]["cmu"][split][f])
        self.assertEqual(
            result_report("audit")["leakage_audit"]["cmu_vs_external"][
                "cmu_test_vs_au"
            ]["shared_source_stems"],
            7,
        )

    def test_figures_match_reports(self):
        models = historical_report("comparison")["models"]
        self.assertEqual(chart(models), (ROOT / "docs/comparison.svg").read_text())
        self.assertEqual(
            recall_chart(models, historical_report("transfer")),
            (ROOT / "docs/recall.svg").read_text(),
        )
