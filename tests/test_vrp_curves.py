"""Dedicated tests for evaluation.vrp_curves, benchmarks/results/vrp-curves.json, and public VRP charts."""

import json
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from detect import ROOT, detect, filter_candidates, letterbox, overlap, session
from evaluation import RESULTS_DIR
from evaluation.external import sha256sums
from evaluation.plots.plot_vrp_charts import (
    CMU_ORDER,
    VRP_ORDER,
    collect_model_sizes_mib,
    render_overview,
    render_vrp_pr,
)
from evaluation.vrp_curves import (
    CLI_MAX_DETECTIONS,
    DEFAULT_CUTOFFS,
    VRP_KEYS,
    compute_pr_and_sweep,
    match_image_detections,
    verify_against_vrp_test,
)


class _StubInput:
    def __init__(self, size):
        self.shape = [1, 3, size, size]


class _StubRuntime:
    def __init__(self, size, output):
        self._size = size
        self._output = output

    def get_inputs(self):
        return [_StubInput(self._size)]

    def run(self, _names, _feeds):
        return [self._output]


def _synthetic_output(size, entries):
    n = sum((size // s) ** 2 for s in (8, 16, 32))
    out = np.zeros((1, 5, n), dtype=np.float32)
    for idx, (cx, cy, bw, bh, score) in enumerate(entries):
        out[0, :, idx] = [cx, cy, bw, bh, score]
    return out


def _scalar_detect_reference(runtime, image, threshold=0.05, *, max_detections=3):
    """Independent scalar reference using detect.letterbox + detect.overlap."""
    size = runtime.get_inputs()[0].shape[2]
    x, (w, h, a, b, left, top) = letterbox(image, size)
    output = runtime.run(["output0"], {"images": x})[0]
    scores = output[0, 4]
    boxes = (output[0, :4].T - [left, top, 0, 0]) / [a, b, a, b]
    results = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] <= threshold or len(results) == max_detections:
            break
        cx, cy, bw, bh = boxes[i]
        box = [
            float(max(0.0, cx - bw / 2) * w),
            float(max(0.0, cy - bh / 2) * h),
            float(min(1.0, cx + bw / 2) * w),
            float(min(1.0, cy + bh / 2) * h),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if all(overlap(box, prev["xyxy"]) <= 0.45 for prev in results):
            results.append({"score": float(scores[i]), "xyxy": box})
    return results


def _detect_via_curves_path(
    runtime, image, threshold=0.05, *, max_detections=3, stable_sort=True
):
    """Exercise the shared letterbox + filter_candidates path used by vrp_curves."""
    size = runtime.get_inputs()[0].shape[2]
    x, geom = letterbox(image, size)
    output = runtime.run(["output0"], {"images": x})[0]
    scores, boxes = filter_candidates(
        output,
        geom[0],
        geom[1],
        size,
        threshold=threshold,
        max_detections=max_detections,
        geometry=geom,
        stable_sort=stable_sort,
    )
    return [
        {"score": float(s), "xyxy": [float(c) for c in b]}
        for s, b in zip(scores, boxes)
    ]


class TestVectorizedCandidateFiltering(unittest.TestCase):
    def test_matches_detect_on_synthetic_wide_tall_and_square(self):
        for size in (256, 320, 480, 640):
            entries = [
                (size * 0.50, size * 0.50, size * 0.20, size * 0.10, 0.91),
                # High-IoU duplicate of box 0 -> must be suppressed by NMS (>0.45)
                (size * 0.51, size * 0.50, size * 0.20, size * 0.10, 0.85),
                # Distinct second box near edge (triggers clamping)
                (size * 0.96, size * 0.10, size * 0.16, size * 0.10, 0.72),
                # Zero-area box outside left border -> discarded
                (-20.0, size * 0.50, 10.0, 10.0, 0.80),
                # Exact threshold boundary (0.05) -> excluded by strict >
                (size * 0.20, size * 0.80, size * 0.10, size * 0.08, 0.05),
                # Just above threshold
                (size * 0.20, size * 0.20, size * 0.12, size * 0.08, 0.051),
                # Fourth valid box -> excluded by max_detections=3, included at 100
                (size * 0.80, size * 0.80, size * 0.12, size * 0.08, 0.06),
            ]
            out = _synthetic_output(size, entries)
            stub = _StubRuntime(size, out)
            for dims in ((640, 360), (360, 640), (640, 640)):
                im = Image.new("RGB", dims, (40, 60, 80))
                for max_det in (1, 3, 100):
                    with self.subTest(size=size, dims=dims, max_det=max_det):
                        reference = _scalar_detect_reference(
                            stub, im, threshold=0.05, max_detections=max_det
                        )
                        expected = detect(
                            stub, im, threshold=0.05, max_detections=max_det
                        )
                        actual = _detect_via_curves_path(
                            stub, im, threshold=0.05, max_detections=max_det
                        )
                        self.assertEqual(actual, expected)
                        self.assertEqual(len(actual), len(reference))
                        for e, a in zip(reference, actual):
                            self.assertAlmostEqual(a["score"], e["score"], places=12)
                            for ec, ac in zip(e["xyxy"], a["xyxy"]):
                                self.assertAlmostEqual(ac, ec, places=9)

    def test_matches_detect_on_real_vrp_session(self):
        rt = session(256, "int8", family="vrp")
        for dims in ((640, 400), (400, 640)):
            im = Image.new("RGB", dims, (90, 100, 110))
            draw = ImageDraw.Draw(im)
            draw.rectangle([120, 160, 280, 220], fill=(240, 240, 240), outline=(20, 20, 20), width=4)
            reference = _scalar_detect_reference(rt, im, threshold=0.05, max_detections=3)
            expected = detect(rt, im, threshold=0.05, max_detections=3)
            actual = _detect_via_curves_path(rt, im, threshold=0.05, max_detections=3)
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), len(reference))
            for e, a in zip(reference, actual):
                self.assertAlmostEqual(a["score"], e["score"], places=12)
                for ec, ac in zip(e["xyxy"], a["xyxy"]):
                    self.assertAlmostEqual(ac, ec, places=9)

    def test_validation_guards(self):
        out = _synthetic_output(256, [])
        with self.assertRaises(ValueError):
            filter_candidates(out, 100, 100, 256, threshold=-0.1)
        with self.assertRaises(ValueError):
            filter_candidates(out, 100, 100, 256, threshold=1.1)
        with self.assertRaises(ValueError):
            filter_candidates(out, 100, 100, 256, max_detections=0)
        with self.assertRaises(ValueError):
            filter_candidates(out, 100, 100, 256, max_detections=101)
        with self.assertRaises(ValueError):
            filter_candidates(np.zeros((1, 5, 10), dtype=np.float32), 100, 100, 256)
        bad = out.copy()
        bad[0, 4, 0] = np.nan
        with self.assertRaises(ValueError):
            filter_candidates(bad, 100, 100, 256)


class TestPRAndSweepMath(unittest.TestCase):
    def test_greedy_matching_and_top3_vs_top100_sweep(self):
        # Image 1: 4 plates, model detects all 4 with decreasing scores + 1 duplicate FP
        gt_img1 = [
            [0.0, 0.0, 10.0, 10.0],
            [20.0, 0.0, 30.0, 10.0],
            [40.0, 0.0, 50.0, 10.0],
            [60.0, 0.0, 70.0, 10.0],
        ]
        det_scores = np.array([0.90, 0.80, 0.70, 0.60, 0.40], dtype=np.float64)
        det_boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],  # rank 0: TP (gt 0)
                [0.0, 0.0, 10.0, 10.0],  # rank 1: FP (gt 0 already matched)
                [20.0, 0.0, 30.0, 10.0],  # rank 2: TP (gt 1)
                [40.0, 0.0, 50.0, 10.0],  # rank 3: TP (gt 2) -> dropped by top3!
                [60.0, 0.0, 70.0, 10.0],  # rank 4: TP (gt 3) -> dropped by top3!
            ],
            dtype=np.float64,
        )
        is_tp = match_image_detections(gt_img1, det_scores, det_boxes)
        self.assertEqual(is_tp.tolist(), [1, 0, 1, 1, 1])

        ranks = np.arange(len(det_scores), dtype=np.int32)
        res = compute_pr_and_sweep(
            det_scores, is_tp, ranks, total_plates=4, cutoffs=(0.05, 0.50, 0.95)
        )
        self.assertEqual(res["detections_total"], 5)
        self.assertAlmostEqual(res["max_recall_100"], 1.0)
        self.assertAlmostEqual(res["max_recall_3"], 0.5)
        self.assertEqual(len(res["precision_envelope_101"]), 101)
        # Envelope must be non-increasing
        env = res["precision_envelope_101"]
        self.assertTrue(all(env[i] >= env[i + 1] - 1e-12 for i in range(100)))
        self.assertAlmostEqual(res["ap50_101"], sum(env) / 101.0)

        # At 0.05: top3 keeps ranks 0,1,2 -> TP=2, FP=1, FN=2; top100 keeps all 5 -> TP=4, FP=1
        s05 = res["sweep"][0]
        self.assertEqual((s05["tp"], s05["fp"], s05["fn"]), (2, 1, 2))
        self.assertEqual(
            (s05["top100"]["tp"], s05["top100"]["fp"], s05["top100"]["fn"]), (4, 1, 0)
        )
        # At 0.95: zero detections -> precision=0, precision_ci95=None
        s95 = res["sweep"][2]
        self.assertEqual((s95["tp"], s95["fp"], s95["fn"]), (0, 0, 4))
        self.assertEqual(s95["precision"], 0.0)
        self.assertIsNone(s95["precision_ci95"])

    def test_verify_against_vrp_test_rejects_mismatch(self):
        report = json.loads((RESULTS_DIR / "vrp-curves.json").read_text())
        tampered = json.loads(json.dumps(report))
        for row in tampered["models"]["vrp-256-int8"]["sweep"]:
            if abs(row["threshold"] - 0.05) < 1e-12:
                row["fp"] += 1
        with self.assertRaises(ValueError):
            verify_against_vrp_test(tampered, RESULTS_DIR / "vrp-test.json")


class TestPublishedVrpCurvesReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_text = (RESULTS_DIR / "vrp-curves.json").read_text()
        cls.report = json.loads(cls.raw_text)
        cls.vrp_test = json.loads((RESULTS_DIR / "vrp-test.json").read_text())
        cls.manifest = sha256sums(ROOT)

    def test_exact_parity_with_vrp_test_and_manifest(self):
        self.assertEqual(set(self.report["models"]), set(VRP_KEYS))
        self.assertEqual(self.report["dataset"]["images"], 882)
        self.assertEqual(self.report["dataset"]["plates"], 902)
        self.assertEqual(self.report["cli_max_detections"], CLI_MAX_DETECTIONS)
        self.assertEqual(self.report["cutoffs"], list(DEFAULT_CUTOFFS))

        ver = verify_against_vrp_test(self.report, RESULTS_DIR / "vrp-test.json")
        self.assertTrue(ver["all_counts_exact_match"])
        self.assertLess(ver["max_ap50_abs_diff"], 1e-4)

        for key in VRP_KEYS:
            with self.subTest(model=key):
                row = self.report["models"][key]
                self.assertEqual(row["sha256"], self.manifest[f"models/{key}.onnx"])
                self.assertEqual(row["sha256"], self.vrp_test[key]["sha256"])

    def test_curve_and_sweep_invariants(self):
        for key in VRP_KEYS:
            with self.subTest(model=key):
                row = self.report["models"][key]
                env = row["precision_envelope_101"]
                self.assertEqual(len(env), 101)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in env))
                self.assertTrue(all(env[i] >= env[i + 1] - 1e-12 for i in range(100)))
                self.assertAlmostEqual(row["ap50_101"], sum(env) / 101.0, places=12)

                pts = row["pr_curve"]
                self.assertGreater(len(pts), 30)
                prev_score = float("inf")
                for pt in pts:
                    self.assertLessEqual(pt["score"], prev_score + 1e-12)
                    prev_score = pt["score"]
                    self.assertAlmostEqual(pt["recall"], pt["tp"] / 902.0, places=12)
                    self.assertAlmostEqual(
                        pt["precision"], pt["tp"] / (pt["tp"] + pt["fp"]), places=12
                    )

                prev_tp = 902
                prev_fp = 10**9
                for s in row["sweep"]:
                    tp, fp, fn = s["tp"], s["fp"], s["fn"]
                    self.assertEqual(tp + fn, 902)
                    self.assertLessEqual(tp, prev_tp)
                    self.assertLessEqual(fp, prev_fp)
                    prev_tp, prev_fp = tp, fp
                    self.assertAlmostEqual(s["recall"], tp / 902.0, places=12)
                    self.assertAlmostEqual(s["precision"], tp / max(1, tp + fp), places=12)
                    self.assertAlmostEqual(s["f1"], 2 * tp / (2 * tp + fp + fn), places=12)
                    self.assertLessEqual(s["recall_ci95"]["low"], s["recall"])
                    self.assertGreaterEqual(s["recall_ci95"]["high"], s["recall"])
                    if tp + fp > 0:
                        self.assertLessEqual(s["precision_ci95"]["low"], s["precision"])
                        self.assertGreaterEqual(s["precision_ci95"]["high"], s["precision"])
                    else:
                        self.assertIsNone(s["precision_ci95"])
                    self.assertLessEqual(tp, s["top100"]["tp"])
                    self.assertLessEqual(fp, s["top100"]["fp"])

    def test_no_private_paths_or_lh_references(self):
        self.assertNotRegex(self.raw_text, r"/(Users|home)/")
        self.assertNotRegex(self.raw_text.lower(), r"\bvrp-lh\b|\blh\b")


class TestVrpCharts(unittest.TestCase):
    def test_svgs_match_reports_byte_for_byte(self):
        curves = json.loads((RESULTS_DIR / "vrp-curves.json").read_text())
        vrp_test = json.loads((RESULTS_DIR / "vrp-test.json").read_text())
        external = json.loads((RESULTS_DIR / "external.json").read_text())
        sizes = collect_model_sizes_mib(ROOT)

        self.assertEqual(render_vrp_pr(curves), (ROOT / "docs/vrp-pr.svg").read_text())
        self.assertEqual(
            render_overview(vrp_test, external, sizes),
            (ROOT / "docs/overview.svg").read_text(),
        )

    def test_svgs_well_formed_accessible_and_public_only(self):
        ns = {"svg": "http://www.w3.org/2000/svg"}
        for rel in ("docs/vrp-pr.svg", "docs/overview.svg"):
            with self.subTest(svg=rel):
                text = (ROOT / rel).read_text()
                root = ET.fromstring(text)
                self.assertEqual(root.attrib.get("role"), "img")
                self.assertEqual(root.attrib.get("aria-labelledby"), "title desc")
                self.assertIn("viewBox", root.attrib)
                # Responsive viewBox-only sizing (matches docs/comparison.svg)
                self.assertNotIn("width", root.attrib)
                self.assertNotIn("height", root.attrib)
                title = root.find("svg:title", ns)
                desc = root.find("svg:desc", ns)
                self.assertIsNotNone(title)
                self.assertIsNotNone(desc)
                self.assertTrue(title.text and title.text.strip())
                self.assertTrue(desc.text and desc.text.strip())
                # Strictly omit LH references and private paths
                self.assertNotRegex(text.lower(), r"\bvrp-lh\b|\blh\b")
                self.assertNotRegex(text, r"/(Users|home)/")

        overview = (ROOT / "docs/overview.svg").read_text()
        self.assertIn("IN-DOMAIN ON VRP TEST", overview)
        self.assertIn("OUT-OF-DOMAIN · ZERO-SHOT", overview)
        for size in (256, 320, 480, 640):
            self.assertIn(f"VRP {size}", overview)
        for size in (256, 320):
            self.assertIn(f"CMU {size}", overview)
        self.assertEqual(len(VRP_ORDER) + len(CMU_ORDER), 12)

        vrp_pr = (ROOT / "docs/vrp-pr.svg").read_text()
        for size in (256, 320, 480, 640):
            self.assertIn(f"VRP {size}", vrp_pr)
        self.assertIn("0.05 CLI default", vrp_pr)

    def test_plot_script_has_no_lh_references(self):
        text = (ROOT / "evaluation/plots/plot_vrp_charts.py").read_text()
        self.assertNotRegex(text.lower(), r"\bvrp-lh\b|\blh\b")
        self.assertNotRegex(text, r"/(Users|home)/")

    def test_cli_write_to_tempdir(self):
        curves = json.loads((RESULTS_DIR / "vrp-curves.json").read_text())
        vrp_test = json.loads((RESULTS_DIR / "vrp-test.json").read_text())
        external = json.loads((RESULTS_DIR / "external.json").read_text())
        sizes = collect_model_sizes_mib(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "vrp-pr.svg"
            p2 = Path(tmp) / "overview.svg"
            p1.write_text(render_vrp_pr(curves))
            p2.write_text(render_overview(vrp_test, external, sizes))
            self.assertTrue(re.search(r"<polyline\b", p1.read_text()))
            self.assertTrue(re.search(r"<rect\b", p2.read_text()))


if __name__ == "__main__":
    unittest.main()
