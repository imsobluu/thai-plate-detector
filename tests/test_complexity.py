"""Checks for ONNX complexity report, environment capture, and safe metadata packaging.

Report and environment tests run with inference dependencies alone. Install
`onnx==1.23.2` in an isolated Python 3.12 environment to run the full ONNX
graph-recomputation and metadata-stamping tests:
    python -m unittest tests/test_complexity.py -v
"""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.environment import (
    capture_runtime_env,
    extract_shipped_provenance,
    parse_requirements,
)

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None

if HAS_ONNX:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from training.complexity import analyze_model, build_report
    from training.complexity import main as complexity_main
    from training.package import (
        default_description,
        package_exports,
        stamp_file,
        stamp_model_bytes,
        verify_pair,
    )

LOCAL_PATH_RE = re.compile(r"/(?:tmp|Users|home|content)/|[A-Za-z]:\\Users\\")


def _load_sha256sums():
    checks = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


def _build_synthetic_onnx(tmp_path, *, bad_dfl=False):
    """Build a tiny valid opset-17 graph with grouped Conv, QDQ Conv, DFL Conv, and non-Conv ops."""
    x_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4, 8, 8])
    y_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 4, 4])

    # Conv 1 (FP32, grouped=2): (1, 4, 8, 8) -> (1, 6, 4, 4) with k=3, s=2, p=1
    # Weight shape: (6, 2, 3, 3) = 108 weights, bias = 6
    # MACs = 1 * 6 * 4 * 4 * 2 * 3 * 3 = 1728; bias_adds = 96
    w1 = numpy_helper.from_array(
        np.ones((6, 2, 3, 3), dtype=np.float32) * 0.1, name="w1"
    )
    b1 = numpy_helper.from_array(np.zeros((6,), dtype=np.float32), name="b1")

    # Conv 2 (QDQ INT8): (1, 6, 4, 4) -> (1, 16, 4, 4) with k=1, s=1, p=0
    # Weight shape: (16, 6, 1, 1) = 96 weights, bias = 16
    # MACs = 1 * 16 * 4 * 4 * 6 * 1 * 1 = 1536; bias_adds = 256
    x2_scale = numpy_helper.from_array(np.array(0.05, dtype=np.float32), name="x2_s")
    x2_zp = numpy_helper.from_array(np.array(0, dtype=np.int8), name="x2_zp")
    w2_q = numpy_helper.from_array(np.ones((16, 6, 1, 1), dtype=np.int8), name="w2_q")
    w2_scale = numpy_helper.from_array(
        np.full((16,), 0.02, dtype=np.float32), name="w2_s"
    )
    w2_zp = numpy_helper.from_array(np.zeros((16,), dtype=np.int8), name="w2_zp")
    b2_q = numpy_helper.from_array(np.zeros((16,), dtype=np.int32), name="b2_q")
    b2_scale = numpy_helper.from_array(
        np.full((16,), 0.001, dtype=np.float32), name="b2_s"
    )
    b2_zp = numpy_helper.from_array(np.zeros((16,), dtype=np.int32), name="b2_zp")

    # Conv 3 (DFL fixed projection): (1, 16, 4, 4) -> (1, 1, 4, 4) with k=1, no bias
    # Weight shape: (1, 16, 1, 1) = 16 constant elements (0..15)
    # MACs = 1 * 1 * 4 * 4 * 16 * 1 * 1 = 256; bias_adds = 0
    dfl_vals = np.arange(16, dtype=np.float32) + (1.0 if bad_dfl else 0.0)
    w_dfl = numpy_helper.from_array(dfl_vals.reshape(1, 16, 1, 1), name="w_dfl")

    nodes = [
        helper.make_node(
            "Conv",
            ["images", "w1", "b1"],
            ["c1"],
            name="/model.0/conv/Conv",
            group=2,
            strides=[2, 2],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Sigmoid", ["c1"], ["s1"], name="/model.0/act/Sigmoid"),
        helper.make_node("Mul", ["c1", "s1"], ["a1"], name="/model.0/act/Mul"),
        helper.make_node("QuantizeLinear", ["a1", "x2_s", "x2_zp"], ["a1_q"]),
        helper.make_node("DequantizeLinear", ["a1_q", "x2_s", "x2_zp"], ["a1_dq"]),
        helper.make_node(
            "DequantizeLinear", ["w2_q", "w2_s", "w2_zp"], ["w2_dq"], axis=0
        ),
        helper.make_node(
            "DequantizeLinear", ["b2_q", "b2_s", "b2_zp"], ["b2_dq"], axis=0
        ),
        helper.make_node(
            "Conv",
            ["a1_dq", "w2_dq", "b2_dq"],
            ["c2"],
            name="/model.1/conv/Conv",
        ),
        helper.make_node(
            "Conv",
            ["c2", "w_dfl"],
            ["out"],
            name="/model.22/dfl/conv/Conv",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_graph",
        [x_info],
        [y_info],
        initializer=[
            w1,
            b1,
            x2_scale,
            x2_zp,
            w2_q,
            w2_scale,
            w2_zp,
            b2_q,
            b2_scale,
            b2_zp,
            w_dfl,
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    tmp_path.write_bytes(model.SerializeToString())
    return tmp_path


class ComplexityReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (ROOT / "benchmarks" / "results" / "complexity.json").read_text(
                encoding="utf-8"
            )
        )
        self.sums = _load_sha256sums()

    def test_report_matches_manifest_and_file_sizes(self):
        self.assertEqual(
            list(self.report["models"].keys()),
            ["320-int8", "320-fp32", "256-int8", "256-fp32"],
        )
        conv = self.report["conventions"]
        self.assertEqual(conv["batch_size"], 1)
        self.assertEqual(conv["flops_per_mac"], 2)
        self.assertEqual(conv["giga_divisor"], 1_000_000_000)
        self.assertFalse(conv["bias_adds_included_in_flops"])
        self.assertFalse(conv["dfl_included_in_learned_params"])
        self.assertFalse(conv["non_conv_ops_included_in_flops"])
        self.assertFalse(conv["qdq_ops_included_in_flops"])

        for key, entry in self.report["models"].items():
            with self.subTest(model=key):
                rel = entry["file"]
                self.assertEqual(rel, f"models/plate-{key}.onnx")
                self.assertEqual(entry["sha256"], self.sums[rel])
                self.assertEqual(entry["bytes"], (ROOT / rel).stat().st_size)

    def test_parameter_and_compute_identities(self):
        models = self.report["models"]
        for key, entry in models.items():
            with self.subTest(model=key):
                p = entry["parameters"]
                c = entry["compute"]
                g = entry["graph"]

                self.assertEqual(p["fused_learned_total"], 3_005_827)
                self.assertEqual(p["learned_conv_weights"], 3_000_432)
                self.assertEqual(p["learned_conv_biases"], 5_395)
                self.assertEqual(
                    p["learned_conv_weights"] + p["learned_conv_biases"],
                    p["fused_learned_total"],
                )
                self.assertEqual(p["dfl_constant_elements"], 16)
                self.assertEqual(p["all_conv_elements"], 3_005_843)
                self.assertEqual(p["other_initializer_elements"], 0)
                self.assertEqual(
                    p["fused_learned_total"]
                    + p["dfl_constant_elements"]
                    + p["qdq_total_elements"]
                    + p["other_initializer_elements"],
                    p["all_initializer_elements"],
                )

                self.assertEqual(g["conv_nodes"]["total"], 64)
                self.assertEqual(g["conv_nodes"]["learned"], 63)
                self.assertEqual(g["conv_nodes"]["dfl_constant"], 1)
                self.assertEqual(g["unexpected_mac_ops"], {})
                self.assertNotIn("Conv", g["uncounted_op_counts"])
                self.assertEqual(
                    {k: v for k, v in g["op_counts"].items() if k != "Conv"},
                    g["uncounted_op_counts"],
                )

                for bucket in (
                    "conv_all",
                    "conv_learned",
                    "conv_dfl",
                    "conv_quantized",
                    "conv_fp32",
                ):
                    self.assertEqual(c[bucket]["flops"], 2 * c[bucket]["macs"])
                    self.assertEqual(
                        c[bucket]["gmacs"], round(c[bucket]["macs"] / 1e9, 9)
                    )
                    self.assertEqual(
                        c[bucket]["gflops"], round(c[bucket]["flops"] / 1e9, 9)
                    )

                self.assertEqual(
                    c["conv_all"]["macs"],
                    c["conv_learned"]["macs"] + c["conv_dfl"]["macs"],
                )
                self.assertEqual(
                    c["conv_all"]["macs"],
                    c["conv_quantized"]["macs"] + c["conv_fp32"]["macs"],
                )

        # Exact FP32/INT8 compute parity and exact (256/320)^2 = 16/25 spatial scaling
        for size in ("320", "256"):
            for bucket in ("conv_all", "conv_learned", "conv_dfl"):
                self.assertEqual(
                    models[f"{size}-fp32"]["compute"][bucket],
                    models[f"{size}-int8"]["compute"][bucket],
                )
            self.assertEqual(
                models[f"{size}-fp32"]["compute"]["conv_bias_adds"],
                models[f"{size}-int8"]["compute"]["conv_bias_adds"],
            )

        for bucket in ("conv_all", "conv_learned", "conv_dfl"):
            m320 = models["320-fp32"]["compute"][bucket]["macs"]
            m256 = models["256-fp32"]["compute"][bucket]["macs"]
            self.assertEqual(m256 * 25, m320 * 16)
        self.assertEqual(
            models["256-fp32"]["compute"]["conv_bias_adds"] * 25,
            models["320-fp32"]["compute"]["conv_bias_adds"] * 16,
        )


class EnvironmentTests(unittest.TestCase):
    def test_training_requirements_only_uses_known_versions(self):
        req_text = (ROOT / "training" / "requirements.txt").read_text(encoding="utf-8")
        self.assertIsNone(LOCAL_PATH_RE.search(req_text))
        parsed = parse_requirements(ROOT / "training" / "requirements.txt")
        self.assertEqual(parsed["includes"], ["../requirements.txt"])
        self.assertEqual(
            parsed["packages"],
            {
                "onnx": "1.23.2",
                "ultralytics": "8.4.165",
                "torch": "2.14.1",
                "PyYAML": None,
            },
        )

    def test_runtime_capture_is_path_safe(self):
        env = capture_runtime_env()
        rendered = json.dumps(env)
        self.assertIsNone(LOCAL_PATH_RE.search(rendered))
        self.assertIn("version", env["python"])
        self.assertIn("numpy", env["packages"])
        self.assertIn("onnxruntime", env["packages"])
        self.assertIn("torch_installed", env["torch_cuda"])

    def test_shipped_provenance_records_known_and_unknown_fields(self):
        prov = extract_shipped_provenance(ROOT)
        self.assertEqual(
            prov["inference_requirements"],
            {"numpy": "2.5.5", "onnxruntime": "1.31.1", "Pillow": "13.0.0"},
        )
        verified = prov["verified_from_artifacts"]
        self.assertIn("8.4.165", verified["ultralytics_versions"])
        self.assertEqual(
            verified["recorded_original_int8_sha256"],
            {
                "320-int8": "03a175f04e9be41a21ce8c6a51b7d49d013a3d7e32bc847da242f5140946a82b",
                "256-int8": "5a22e80180d2317ab4b9ebe784e186e78b7fd61391179089b8a59b9a60dcf501",
            },
        )
        self.assertIn("colab_gpu_model", prov["unrecorded_historical_fields"])
        self.assertIn("cuda_toolkit_version", prov["unrecorded_historical_fields"])


@unittest.skipUnless(HAS_ONNX, "requires onnx")
class OnnxComplexityTests(unittest.TestCase):
    def test_live_report_matches_committed_json_exactly(self):
        report_path = ROOT / "benchmarks" / "results" / "complexity.json"
        committed = json.loads(report_path.read_text(encoding="utf-8"))
        recomputed = build_report(ROOT)
        self.assertEqual(recomputed, committed)
        self.assertEqual(complexity_main(["--check", str(report_path)]), 0)

    def test_synthetic_conv_qdq_and_dfl_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _build_synthetic_onnx(Path(tmp) / "tiny.onnx")
            res = analyze_model(path)
            self.assertEqual(res["parameters"]["learned_conv_weights"], 108 + 96)
            self.assertEqual(res["parameters"]["learned_conv_biases"], 6 + 16)
            self.assertEqual(res["parameters"]["fused_learned_total"], 226)
            self.assertEqual(res["parameters"]["dfl_constant_elements"], 16)
            self.assertEqual(res["parameters"]["qdq_scale_tensors"], 3)
            self.assertEqual(res["parameters"]["qdq_scale_elements"], 1 + 16 + 16)
            self.assertEqual(res["parameters"]["qdq_zero_point_tensors"], 3)
            self.assertEqual(res["parameters"]["qdq_zero_point_elements"], 1 + 16 + 16)
            self.assertEqual(res["parameters"]["other_initializer_elements"], 0)

            self.assertEqual(res["compute"]["conv_learned"]["macs"], 1728 + 1536)
            self.assertEqual(res["compute"]["conv_dfl"]["macs"], 256)
            self.assertEqual(res["compute"]["conv_all"]["macs"], 1728 + 1536 + 256)
            self.assertEqual(res["compute"]["conv_quantized"]["macs"], 1536)
            self.assertEqual(res["compute"]["conv_fp32"]["macs"], 1728 + 256)
            self.assertEqual(res["compute"]["conv_bias_adds"], 96 + 256)
            self.assertEqual(
                res["graph"]["uncounted_op_counts"],
                {"DequantizeLinear": 3, "Mul": 1, "QuantizeLinear": 1, "Sigmoid": 1},
            )

    def test_modified_dfl_values_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _build_synthetic_onnx(Path(tmp) / "bad-dfl.onnx", bad_dfl=True)
            with self.assertRaises(ValueError):
                analyze_model(path)

    def test_shipped_provenance_extracts_torch_producer(self):
        prov = extract_shipped_provenance(ROOT)
        verified = prov["verified_from_artifacts"]
        self.assertTrue(verified["onnx_metadata_inspected"])
        self.assertEqual(verified["torch_export_producer_versions"], ["2.14.1"])
        self.assertEqual(verified["ultralytics_versions"], ["8.4.165"])


@unittest.skipUnless(HAS_ONNX, "requires onnx")
class PackagingTests(unittest.TestCase):
    def test_stamping_shipped_models_is_idempotent(self):
        sums = _load_sha256sums()
        for size in (256, 320):
            for precision in ("fp32", "int8"):
                rel = f"models/plate-{size}-{precision}.onnx"
                raw = (ROOT / rel).read_bytes()
                with self.subTest(model=f"{size}-{precision}"):
                    stamped, rec = stamp_model_bytes(raw, size, precision)
                    self.assertEqual(stamped, raw)
                    self.assertEqual(rec["pre_sha256"], sums[rel])
                    self.assertEqual(rec["post_sha256"], sums[rel])
                    self.assertTrue(rec["graph_unchanged"])
                    self.assertFalse(rec["description_changed"])
                    self.assertEqual(
                        rec["stamped_description"], default_description(size, precision)
                    )

    def test_round_trip_stamp_preserves_graph_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sources = {}
            for size in (256, 320):
                for precision in ("fp32", "int8"):
                    shipped = ROOT / "models" / f"plate-{size}-{precision}.onnx"
                    model = onnx.load(str(shipped))
                    for prop in model.metadata_props:
                        if prop.key == "description":
                            prop.value = (
                                "Ultralytics best model trained on "
                                "/tmp/rebuild/data.yaml"
                            )
                    pre_path = tmp_dir / f"pre-{size}-{precision}.onnx"
                    pre_path.write_bytes(model.SerializeToString())
                    sources[(size, precision)] = pre_path

            staged_models = tmp_dir / "staged_models"
            staged_sums = tmp_dir / "SHA256SUMS"
            log = package_exports(sources, staged_models, sha256sums_path=staged_sums)

            self.assertEqual(
                staged_sums.read_text(encoding="utf-8"),
                "".join(
                    line
                    for line in (ROOT / "SHA256SUMS").read_text().splitlines(True)
                    if "  models/plate-" in line
                ),
            )
            self.assertIsNone(LOCAL_PATH_RE.search(json.dumps(log)))

            for size in (256, 320):
                for precision in ("fp32", "int8"):
                    key = f"{size}-{precision}"
                    rec = log["exports"][key]
                    shipped = ROOT / "models" / f"plate-{size}-{precision}.onnx"
                    staged = staged_models / f"plate-{size}-{precision}.onnx"
                    self.assertTrue(rec["graph_unchanged"])
                    self.assertTrue(rec["description_changed"])
                    self.assertNotEqual(rec["pre_sha256"], rec["post_sha256"])
                    self.assertEqual(
                        staged.read_bytes(),
                        shipped.read_bytes(),
                    )
                    ver = verify_pair(
                        sources[(size, precision)],
                        shipped,
                        size,
                        precision,
                        expected_sha256=hashlib.sha256(
                            shipped.read_bytes()
                        ).hexdigest(),
                    )
                    self.assertTrue(ver["ok"])
                    self.assertTrue(ver["exact_byte_match"])
                    self.assertTrue(ver["graph_identical"])

            if HAS_ORT:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                rng = np.random.default_rng(17)
                sample = rng.random((1, 3, 256, 256), dtype=np.float32)
                for precision in ("int8", "fp32"):
                    pre_sess = ort.InferenceSession(
                        str(sources[(256, precision)]),
                        opts,
                        providers=["CPUExecutionProvider"],
                    )
                    post_sess = ort.InferenceSession(
                        str(staged_models / f"plate-256-{precision}.onnx"),
                        opts,
                        providers=["CPUExecutionProvider"],
                    )
                    out_pre = pre_sess.run(["output0"], {"images": sample})[0]
                    out_post = post_sess.run(["output0"], {"images": sample})[0]
                    self.assertTrue(np.array_equal(out_pre, out_post))

    def test_packaging_safety_guards(self):
        fp32_raw = (ROOT / "models" / "plate-256-fp32.onnx").read_bytes()
        int8_raw = (ROOT / "models" / "plate-256-int8.onnx").read_bytes()

        with self.assertRaises(ValueError):
            stamp_model_bytes(fp32_raw, 256, "int8")
        with self.assertRaises(ValueError):
            stamp_model_bytes(int8_raw, 256, "fp32")
        with self.assertRaises(ValueError):
            stamp_model_bytes(fp32_raw, 320, "fp32")
        with self.assertRaises(ValueError):
            stamp_model_bytes(
                fp32_raw, 256, "fp32", description="trained on /tmp/leak/data.yaml"
            )
        with self.assertRaises(ValueError):
            stamp_model_bytes(
                fp32_raw, 256, "fp32", description="trained on /content/leak/data.yaml"
            )

        # Reject leaked path in another metadata property
        leaked = onnx.load_from_string(fp32_raw)
        extra = leaked.metadata_props.add()
        extra.key = "notes"
        extra.value = "/tmp/example/private/data.yaml"
        with self.assertRaises(ValueError):
            stamp_model_bytes(leaked.SerializeToString(), 256, "fp32")

        # Reject unexpected I/O tensor names
        renamed = onnx.load_from_string(fp32_raw)
        renamed.graph.input[0].name = "input"
        for node in renamed.graph.node:
            for idx, inp in enumerate(node.input):
                if inp == "images":
                    node.input[idx] = "input"
        with self.assertRaises(ValueError):
            stamp_model_bytes(renamed.SerializeToString(), 256, "fp32")

        # Refuse overwriting existing destination without allow_overwrite=True
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.onnx"
            dst = Path(tmp) / "dst.onnx"
            src.write_bytes(fp32_raw)
            dst.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                stamp_file(src, dst, 256, "fp32")
            with self.assertRaises(ValueError):
                stamp_file(src, src, 256, "fp32")

            # verify_pair reports ok=False on digest mismatch
            mismatch = verify_pair(
                src,
                ROOT / "models" / "plate-256-fp32.onnx",
                256,
                "fp32",
                expected_sha256="0" * 64,
            )
            self.assertFalse(mismatch["ok"])
            self.assertFalse(mismatch["manifest_sha256_match"])

            orig_mismatch = verify_pair(
                src,
                ROOT / "models" / "plate-256-fp32.onnx",
                256,
                "fp32",
                expected_original_sha256="0" * 64,
            )
            self.assertFalse(orig_mismatch["ok"])
            self.assertFalse(orig_mismatch["recorded_original_sha256_match"])

    def test_direct_cli_script_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            runs_dir = tmp_dir / "runs"
            for size in (256, 320):
                (runs_dir / str(size)).mkdir(parents=True)
                for precision, name in (
                    ("fp32", "detector.onnx"),
                    ("int8", "detector-int8.onnx"),
                ):
                    shipped = ROOT / "models" / f"plate-{size}-{precision}.onnx"
                    model = onnx.load(str(shipped))
                    for prop in model.metadata_props:
                        if prop.key == "description":
                            prop.value = "Ultralytics best on /tmp/cli-test/data.yaml"
                    (runs_dir / str(size) / name).write_bytes(model.SerializeToString())

            stamped_one = tmp_dir / "stamped-256-fp32.onnx"
            stamp_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training" / "package.py"),
                    "stamp",
                    str(runs_dir / "256" / "detector.onnx"),
                    "--output",
                    str(stamped_one),
                    "--size",
                    "256",
                    "--precision",
                    "fp32",
                ],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(stamp_proc.returncode, 0, stamp_proc.stderr)
            self.assertEqual(
                stamped_one.read_bytes(),
                (ROOT / "models" / "plate-256-fp32.onnx").read_bytes(),
            )
            self.assertIsNone(LOCAL_PATH_RE.search(stamp_proc.stdout))

            verify_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training" / "package.py"),
                    "verify",
                    "--original-dir",
                    str(runs_dir),
                    "--models-dir",
                    str(ROOT / "models"),
                    "--sha256sums",
                    str(ROOT / "SHA256SUMS"),
                ],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(verify_proc.returncode, 0, verify_proc.stderr)
            payload = json.loads(verify_proc.stdout)
            self.assertTrue(payload["all_ok"])
            self.assertEqual(len(payload["models"]), 4)


if __name__ == "__main__":
    unittest.main()
