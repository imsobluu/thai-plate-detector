"""Dedicated tests for VRP training, quantization, metadata stamping, and complexity.

Report and dataset/training-config tests run without PyTorch, Ultralytics, or
ONNX. Install `onnx==1.23.2` alongside `requirements.txt` to execute the full
VRP ONNX complexity, calibration, quantization, and metadata-stamping checks:
    python -m unittest tests/test_vrp_training.py -v
"""

import contextlib
import csv
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import train_vrp

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None

if HAS_ONNX:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from training import package
    from training.complexity import build_report
    from training.complexity import main as complexity_main

if HAS_ONNX and HAS_ORT:
    import onnxruntime as ort

    from training import quantize_vrp

LOCAL_PATH_RE = re.compile(r"/(?:tmp|Users|home|content)/|[A-Za-z]:\\Users\\")
VRP_KEYS = [
    "vrp-256-int8",
    "vrp-256-fp32",
    "vrp-320-int8",
    "vrp-320-fp32",
    "vrp-480-int8",
    "vrp-480-fp32",
    "vrp-640-int8",
    "vrp-640-fp32",
]
VRP_DESCRIPTION = (
    "YOLOv8n license plate detector trained on Vehicle Registration Plates v1"
)


def _load_sha256sums():
    checks = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


def _jpeg_bytes(size, color):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _write_coco_zip(path, items):
    """Create a synthetic single-class COCO ZIP matching VRP archive layout."""
    images = []
    annotations = []
    ann_id = 1
    with zipfile.ZipFile(path, "w") as zf:
        for img_id, (file_name, raw, width, height, bboxes, cat_id) in enumerate(
            items, start=1
        ):
            images.append(
                {
                    "id": img_id,
                    "file_name": file_name,
                    "width": width,
                    "height": height,
                }
            )
            zf.writestr(file_name, raw)
            for bbox in bboxes:
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": bbox,
                    }
                )
                ann_id += 1
        zf.writestr(
            "_annotations.coco.json",
            json.dumps({"images": images, "annotations": annotations}),
        )


def _build_synthetic_vrp_fp32(path, size=256):
    """Build a small valid opset-17 FP32 ONNX graph with learned Conv and DFL Conv."""
    x_info = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, [1, 3, size, size]
    )
    out_h = size // 8
    y_info = helper.make_tensor_value_info(
        "output0", TensorProto.FLOAT, [1, 1, out_h, out_h]
    )
    rng = np.random.default_rng(17)
    w1 = numpy_helper.from_array(
        rng.normal(0.0, 0.05, size=(16, 3, 3, 3)).astype(np.float32), name="w1"
    )
    b1 = numpy_helper.from_array(np.zeros((16,), dtype=np.float32), name="b1")
    w_dfl = numpy_helper.from_array(
        np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1), name="w_dfl"
    )
    nodes = [
        helper.make_node(
            "Conv",
            ["images", "w1", "b1"],
            ["c1"],
            name="/model.0/conv/Conv",
            strides=[8, 8],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", ["c1"], ["a1"], name="/model.0/act/Relu"),
        helper.make_node(
            "Conv",
            ["a1", "w_dfl"],
            ["output0"],
            name="/model.22/dfl/conv/Conv",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_vrp_fp32",
        [x_info],
        [y_info],
        initializer=[w1, b1, w_dfl],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    prop = model.metadata_props.add()
    prop.key = "description"
    prop.value = "Ultralytics best model trained on /content/vrp-plates/vrp.yaml"
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    return path


class VrpComplexityReportTests(unittest.TestCase):
    def setUp(self):
        results_dir = ROOT / "benchmarks" / "results"
        self.report = json.loads(
            (results_dir / "vrp-complexity.json").read_text(encoding="utf-8")
        )
        self.cmu_report = json.loads(
            (results_dir / "complexity.json").read_text(encoding="utf-8")
        )
        self.vrp_test = json.loads(
            (results_dir / "vrp-test.json").read_text(encoding="utf-8")
        )
        self.vrp_packaging = json.loads(
            (results_dir / "vrp-packaging.json").read_text(encoding="utf-8")
        )["models"]
        self.sums = _load_sha256sums()

    def test_manifest_cross_report_and_path_hygiene(self):
        self.assertIsNone(LOCAL_PATH_RE.search(json.dumps(self.report)))
        self.assertEqual(self.report["protocol"], self.cmu_report["protocol"])
        self.assertEqual(self.report["conventions"], self.cmu_report["conventions"])
        self.assertEqual(list(self.report["models"].keys()), VRP_KEYS)
        self.assertEqual(set(self.report["models"]), set(self.vrp_test))
        self.assertEqual(set(self.report["models"]), set(self.vrp_packaging))

        expected_anchors = {256: 1344, 320: 2100, 480: 4725, 640: 8400}
        for key, entry in self.report["models"].items():
            with self.subTest(model=key):
                rel = entry["file"]
                self.assertEqual(rel, f"models/{key}.onnx")
                self.assertEqual(entry["sha256"], self.sums[rel])
                self.assertEqual(entry["sha256"], self.vrp_test[key]["sha256"])
                self.assertEqual(entry["sha256"], self.vrp_packaging[key]["sha256"])
                self.assertEqual(entry["bytes"], (ROOT / rel).stat().st_size)
                self.assertEqual(entry["description"], VRP_DESCRIPTION)
                self.assertEqual(entry["ir_version"], 8)
                self.assertEqual(entry["opset"], 17)
                size = entry["size"]
                self.assertEqual(entry["input_shape"], [1, 3, size, size])
                self.assertEqual(entry["output_shape"], [1, 5, expected_anchors[size]])

    def test_parameter_compute_and_quadratic_scaling_identities(self):
        models = self.report["models"]
        for key, entry in models.items():
            with self.subTest(model=key):
                params = entry["parameters"]
                compute = entry["compute"]
                graph = entry["graph"]

                self.assertEqual(params["fused_learned_total"], 3_005_827)
                self.assertEqual(params["learned_conv_weights"], 3_000_432)
                self.assertEqual(params["learned_conv_biases"], 5_395)
                self.assertEqual(params["dfl_constant_elements"], 16)
                self.assertEqual(params["all_conv_elements"], 3_005_843)
                self.assertEqual(params["other_initializer_elements"], 0)
                self.assertEqual(
                    params["fused_learned_total"]
                    + params["dfl_constant_elements"]
                    + params["qdq_total_elements"]
                    + params["other_initializer_elements"],
                    params["all_initializer_elements"],
                )
                self.assertEqual(graph["conv_nodes"]["total"], 64)
                self.assertEqual(graph["conv_nodes"]["learned"], 63)
                self.assertEqual(graph["conv_nodes"]["dfl_constant"], 1)
                self.assertEqual(graph["unexpected_mac_ops"], {})

                if entry["precision"] == "int8":
                    self.assertEqual(graph["conv_nodes"]["quantized"], 63)
                    self.assertEqual(graph["conv_nodes"]["fp32"], 1)
                else:
                    self.assertEqual(graph["conv_nodes"]["quantized"], 0)
                    self.assertEqual(graph["conv_nodes"]["fp32"], 64)

                for bucket in (
                    "conv_all",
                    "conv_learned",
                    "conv_dfl",
                    "conv_quantized",
                    "conv_fp32",
                ):
                    self.assertEqual(
                        compute[bucket]["flops"], 2 * compute[bucket]["macs"]
                    )
                    self.assertEqual(
                        compute[bucket]["gmacs"],
                        round(compute[bucket]["macs"] / 1e9, 9),
                    )
                    self.assertEqual(
                        compute[bucket]["gflops"],
                        round(compute[bucket]["flops"] / 1e9, 9),
                    )
                self.assertEqual(
                    compute["conv_all"]["macs"],
                    compute["conv_learned"]["macs"] + compute["conv_dfl"]["macs"],
                )
                self.assertEqual(
                    compute["conv_all"]["macs"],
                    compute["conv_quantized"]["macs"] + compute["conv_fp32"]["macs"],
                )

        # Exact FP32/INT8 compute parity at every size
        for size in (256, 320, 480, 640):
            for bucket in ("conv_all", "conv_learned", "conv_dfl"):
                self.assertEqual(
                    models[f"vrp-{size}-fp32"]["compute"][bucket],
                    models[f"vrp-{size}-int8"]["compute"][bucket],
                )
            self.assertEqual(
                models[f"vrp-{size}-fp32"]["compute"]["conv_bias_adds"],
                models[f"vrp-{size}-int8"]["compute"]["conv_bias_adds"],
            )

        # Exact quadratic spatial scaling across all 4 sizes vs 640
        for size in (256, 320, 480):
            for bucket in ("conv_all", "conv_learned", "conv_dfl"):
                m_size = models[f"vrp-{size}-fp32"]["compute"][bucket]["macs"]
                m_640 = models["vrp-640-fp32"]["compute"][bucket]["macs"]
                self.assertEqual(m_size * (640 * 640), m_640 * (size * size))
            self.assertEqual(
                models[f"vrp-{size}-fp32"]["compute"]["conv_bias_adds"] * (640 * 640),
                models["vrp-640-fp32"]["compute"]["conv_bias_adds"] * (size * size),
            )

        # Exact architecture parity with CMU on shared resolutions (256 and 320)
        for size in (256, 320):
            for precision in ("int8", "fp32"):
                vrp_entry = models[f"vrp-{size}-{precision}"]
                cmu_entry = self.cmu_report["models"][f"{size}-{precision}"]
                self.assertEqual(vrp_entry["compute"], cmu_entry["compute"])
                self.assertEqual(vrp_entry["graph"], cmu_entry["graph"])
                self.assertEqual(vrp_entry["parameters"], cmu_entry["parameters"])


class VrpTrainingScriptTests(unittest.TestCase):
    def test_pinned_constants_and_training_logs_parity(self):
        self.assertEqual(train_vrp.VRP_SIZES, (256, 320, 480, 640))
        self.assertEqual(
            [split for split, _, _ in train_vrp.VRP_SPLITS], ["valid", "train"]
        )
        self.assertEqual(
            {split: count for split, _, count in train_vrp.VRP_SPLITS},
            {"valid": 1765, "train": 6176},
        )
        self.assertEqual(
            train_vrp.BASE_CHECKPOINT_SHA256,
            "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
        )
        self.assertEqual(
            train_vrp.TRAIN_KWARGS,
            {
                "epochs": 15,
                "patience": 5,
                "batch": 64,
                "device": 0,
                "workers": 2,
                "seed": 17,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "fliplr": 0,
                "flipud": 0,
                "mosaic": 0,
                "close_mosaic": 0,
                "cache": False,
                "plots": False,
                "verbose": False,
                "amp": True,
            },
        )
        self.assertEqual(
            train_vrp.EXPORT_KWARGS,
            {
                "format": "onnx",
                "dynamic": False,
                "simplify": False,
                "opset": 17,
                "batch": 1,
                "half": False,
                "nms": False,
                "device": "cpu",
            },
        )

        # Verify committed training logs match 15 epochs for all 4 VRP sizes
        for size in train_vrp.VRP_SIZES:
            csv_path = ROOT / "training" / f"vrp-{size}.csv"
            with csv_path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), train_vrp.TRAIN_KWARGS["epochs"])
            self.assertEqual(int(rows[-1]["epoch"]), 15)
            self.assertAlmostEqual(float(rows[-1]["lr/pg0"]), 7.6e-5, places=8)

    def test_coco_bbox_to_yolo_clipping_and_guards(self):
        self.assertEqual(
            train_vrp.coco_bbox_to_yolo([10, 20, 30, 40], 100, 200),
            "0 0.25 0.2 0.3 0.2",
        )
        # Box extending outside bounds is clipped to [0, width] x [0, height]
        self.assertEqual(
            train_vrp.coco_bbox_to_yolo([-10, 180, 30, 40], 100, 200),
            "0 0.1 0.95 0.2 0.1",
        )
        with self.assertRaises(ValueError):
            train_vrp.coco_bbox_to_yolo([10, 10, 0, 20], 100, 100)
        with self.assertRaises(ValueError):
            train_vrp.coco_bbox_to_yolo([10, 10, 20, 20], 0, 100)

    def test_prepare_vrp_deduplication_naming_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            shared_raw = _jpeg_bytes((100, 80), (20, 40, 60))
            valid_only = _jpeg_bytes((120, 90), (80, 10, 10))
            train_only = _jpeg_bytes((160, 100), (10, 90, 10))

            valid_zip = tmp_dir / "valid.zip"
            train_zip = tmp_dir / "train.zip"
            _write_coco_zip(
                valid_zip,
                [
                    ("v0.jpg", shared_raw, 100, 80, [[10, 20, 30, 20]], 0),
                    ("v1_dup.jpg", shared_raw, 100, 80, [[10, 20, 30, 20]], 0),
                    ("v2.jpg", valid_only, 120, 90, [[0, 0, 60, 45]], 0),
                ],
            )
            _write_coco_zip(
                train_zip,
                [
                    ("t0_cross_dup.jpg", shared_raw, 100, 80, [[10, 20, 30, 20]], 0),
                    (
                        "t1.jpg",
                        train_only,
                        160,
                        100,
                        [[16, 10, 32, 20], [80, 50, 40, 20]],
                        0,
                    ),
                ],
            )

            work_dir = tmp_dir / "work"
            summary = train_vrp.prepare_vrp(
                work_dir,
                valid_zip=valid_zip,
                train_zip=train_zip,
                verify_hashes=False,
                expected_counts={"valid": 2, "train": 1},
            )
            self.assertEqual(summary["counts"], {"valid": 2, "train": 1})
            self.assertEqual(summary["duplicates_skipped"], {"valid": 1, "train": 1})

            # Preserves exact enumerate indices (0.jpg, 2.jpg in valid; 1.jpg in train)
            self.assertEqual(
                sorted(p.name for p in (work_dir / "vrp/valid/images").glob("*.jpg")),
                ["0.jpg", "2.jpg"],
            )
            self.assertEqual(
                sorted(p.name for p in (work_dir / "vrp/train/images").glob("*.jpg")),
                ["1.jpg"],
            )
            label_lines = (
                (work_dir / "vrp/train/labels/1.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            self.assertEqual(len(label_lines), 2)
            self.assertEqual(label_lines[0], "0 0.2 0.2 0.2 0.2")

            yaml_text = (work_dir / "vrp.yaml").read_text(encoding="utf-8")
            self.assertIn("train: train/images\n", yaml_text)
            self.assertIn("val: valid/images\n", yaml_text)
            self.assertIn("names: [plate]\n", yaml_text)

            # Refuses overwriting non-empty dataset without overwrite=True
            with self.assertRaises(FileExistsError):
                train_vrp.prepare_vrp(
                    work_dir,
                    valid_zip=valid_zip,
                    train_zip=train_zip,
                    verify_hashes=False,
                )

            # Rejects SHA-256 mismatch when verify_hashes=True
            with self.assertRaises(ValueError):
                train_vrp.prepare_vrp(
                    tmp_dir / "work_bad_sha",
                    valid_zip=valid_zip,
                    train_zip=train_zip,
                    verify_hashes=True,
                )

            # Rejects non-zero category_id
            bad_cat_zip = tmp_dir / "bad_cat.zip"
            _write_coco_zip(
                bad_cat_zip,
                [("b0.jpg", valid_only, 120, 90, [[0, 0, 60, 45]], 1)],
            )
            with self.assertRaises(ValueError):
                train_vrp.prepare_vrp(
                    tmp_dir / "work_bad_cat",
                    valid_zip=bad_cat_zip,
                    train_zip=train_zip,
                    verify_hashes=False,
                )

    def test_train_vrp_size_mocked_hyperparameters_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_yaml = tmp_dir / "vrp.yaml"
            data_yaml.write_text(
                f"path: {tmp_dir}/vrp\ntrain: train/images\nval: valid/images\nnames: [plate]\n",
                encoding="utf-8",
            )
            base_pt = tmp_dir / "yolov8n.pt"
            base_pt.write_bytes(b"fake-base-weights")
            work_dir = tmp_dir / "runs"
            out_dir = tmp_dir / "outputs"

            # Rejects unexpected base checkpoint digest
            with self.assertRaises(ValueError):
                train_vrp.train_vrp_size(data_yaml, base_pt, 480, work_dir, out_dir)

            # Mock torch + ultralytics + base SHA-256 without running any GPU job
            fake_settings = {k: True for k in train_vrp.DISABLED_TRACKERS}
            recorded = {"train": [], "export": []}

            class FakeYOLO:
                def __init__(self, weights_path):
                    self.weights_path = weights_path
                    self.trainer = None

                def train(self, **kwargs):
                    recorded["train"].append((self.weights_path, kwargs))
                    run_dir = Path(kwargs["project"]) / kwargs["name"]
                    weights_dir = run_dir / "weights"
                    weights_dir.mkdir(parents=True, exist_ok=True)
                    best = weights_dir / "best.pt"
                    best.write_bytes(b"best-weights")
                    (run_dir / "results.csv").write_text(
                        "epoch,metrics/mAP50(B)\n15,0.979\n", encoding="utf-8"
                    )
                    self.trainer = types.SimpleNamespace(best=best)

                def export(self, **kwargs):
                    recorded["export"].append((self.weights_path, kwargs))
                    exported = Path(self.weights_path).with_suffix(".onnx")
                    exported.write_bytes(b"raw-fp32-onnx")
                    return str(exported)

            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = types.SimpleNamespace(
                is_available=lambda: False,
                get_device_name=lambda: "Mock GPU",
            )
            fake_ultralytics = types.ModuleType("ultralytics")
            fake_ultralytics.YOLO = FakeYOLO
            fake_ultralytics.settings = fake_settings

            fake_sha = train_vrp.sha256_file(base_pt)
            with (
                mock.patch.object(train_vrp, "BASE_CHECKPOINT_SHA256", fake_sha),
                mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "ultralytics": fake_ultralytics},
                ),
            ):
                # Must refuse when CUDA is unavailable
                with self.assertRaises(RuntimeError):
                    train_vrp.train_vrp_size(data_yaml, base_pt, 480, work_dir, out_dir)

                fake_torch.cuda.is_available = lambda: True
                res = train_vrp.train_vrp_size(
                    data_yaml, base_pt, 480, work_dir, out_dir
                )
                self.assertFalse(res["skipped"])
                self.assertEqual(res["size"], 480)
                self.assertEqual(res["onnx"], "vrp-480-fp32.onnx")
                self.assertTrue((out_dir / "vrp-480-fp32.onnx").is_file())
                self.assertTrue((out_dir / "vrp-480-fp32.pt").is_file())
                self.assertTrue((out_dir / "vrp-480.csv").is_file())
                self.assertTrue(all(v is False for v in fake_settings.values()))

                _, train_kwargs = recorded["train"][0]
                self.assertEqual(train_kwargs["imgsz"], 480)
                self.assertEqual(train_kwargs["name"], "fit480")
                for key, expected in train_vrp.TRAIN_KWARGS.items():
                    self.assertEqual(train_kwargs[key], expected)

                _, export_kwargs = recorded["export"][0]
                self.assertEqual(export_kwargs["imgsz"], 480)
                for key, expected in train_vrp.EXPORT_KWARGS.items():
                    self.assertEqual(export_kwargs[key], expected)

                # Refuses overwrite without flag; skips cleanly with skip_existing=True
                with self.assertRaises(FileExistsError):
                    train_vrp.train_vrp_size(data_yaml, base_pt, 480, work_dir, out_dir)
                skipped = train_vrp.train_vrp_size(
                    data_yaml, base_pt, 480, work_dir, out_dir, skip_existing=True
                )
                self.assertTrue(skipped["skipped"])
                self.assertEqual(len(recorded["train"]), 1)


@unittest.skipUnless(HAS_ONNX, "requires onnx")
class VrpOnnxComplexityTests(unittest.TestCase):
    def test_live_vrp_report_matches_committed_json_and_preserves_cmu_default(self):
        results_dir = ROOT / "benchmarks" / "results"
        vrp_report_path = results_dir / "vrp-complexity.json"
        cmu_report_path = results_dir / "complexity.json"

        committed_vrp = json.loads(vrp_report_path.read_text(encoding="utf-8"))
        self.assertEqual(build_report(ROOT, family="vrp"), committed_vrp)
        self.assertEqual(
            complexity_main(["--family", "vrp", "--check", str(vrp_report_path)]),
            0,
        )

        # CMU default behavior remains unchanged
        committed_cmu = json.loads(cmu_report_path.read_text(encoding="utf-8"))
        self.assertEqual(build_report(ROOT), committed_cmu)
        self.assertEqual(
            complexity_main(["--check", str(cmu_report_path)]),
            0,
        )

        with self.assertRaises(ValueError):
            build_report(ROOT, family="unknown")


@unittest.skipUnless(HAS_ONNX and HAS_ORT, "requires onnx and onnxruntime")
class VrpQuantizationAndStampingTests(unittest.TestCase):
    def test_shared_onnx_packaging_utilities_are_reused(self):
        self.assertIs(quantize_vrp.LOCAL_PATH_RE, package.LOCAL_PATH_RE)
        self.assertIs(quantize_vrp.format_sha256sums, package.format_sha256sums)
        self.assertIs(quantize_vrp._sha256_bytes, package.sha256_bytes)
        self.assertIs(quantize_vrp._atomic_write_bytes, package.atomic_write_bytes)
        self.assertIs(quantize_vrp._load_manifest, package.load_manifest)
        self.assertIs(quantize_vrp._write_or_print, package.write_or_print_json)

    def test_calibration_reader_letterbox_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            images_dir = Path(tmp) / "vrp" / "train" / "images"
            images_dir.mkdir(parents=True)
            # Mix wide, tall, and square images with distinct colors
            for i in range(6):
                dims = (400, 200) if i % 2 == 0 else (200, 400)
                (images_dir / f"{i}.jpg").write_bytes(
                    _jpeg_bytes(dims, (30 * i, 20, 200 - 20 * i))
                )

            reader_a = quantize_vrp.VrpCalibrationReader(
                Path(tmp) / "vrp", 256, seed=17, sample_count=4
            )
            reader_b = quantize_vrp.VrpCalibrationReader(
                Path(tmp) / "vrp", 256, seed=17, sample_count=4
            )
            self.assertEqual(reader_a.selected_names, reader_b.selected_names)
            self.assertEqual(len(reader_a.selected_names), 4)

            batches = []
            while (batch := reader_a.get_next()) is not None:
                arr = batch["images"]
                self.assertEqual(arr.shape, (1, 3, 256, 256))
                self.assertEqual(arr.dtype, np.float32)
                self.assertTrue(arr.flags["C_CONTIGUOUS"])
                self.assertGreaterEqual(float(arr.min()), 0.0)
                self.assertLessEqual(float(arr.max()), 1.0)
                # Top-left corner must be letterbox gray (114 / 255) for non-square inputs
                self.assertAlmostEqual(float(arr[0, 0, 0, 0]), 114.0 / 255.0, places=6)
                batches.append(arr)
            self.assertEqual(len(batches), 4)

            with self.assertRaises(ValueError):
                quantize_vrp.VrpCalibrationReader(
                    Path(tmp) / "vrp", 256, sample_count=10
                )

    def test_stamping_all_eight_shipped_vrp_models_is_idempotent(self):
        sums = _load_sha256sums()
        vrp_packaging = json.loads(
            (ROOT / "benchmarks" / "results" / "vrp-packaging.json").read_text(
                encoding="utf-8"
            )
        )["models"]
        for size, precision in quantize_vrp.VRP_EXPORTS:
            key = f"vrp-{size}-{precision}"
            rel = f"models/{key}.onnx"
            raw = (ROOT / rel).read_bytes()
            with self.subTest(model=key):
                stamped, rec = quantize_vrp.stamp_vrp_bytes(raw, size, precision)
                self.assertEqual(stamped, raw)
                self.assertEqual(rec["pre_sha256"], sums[rel])
                self.assertEqual(rec["post_sha256"], sums[rel])
                self.assertEqual(
                    rec["graph_sha256"], vrp_packaging[key]["graph_sha256"]
                )
                self.assertTrue(rec["graph_unchanged"])
                self.assertFalse(rec["description_changed"])
                self.assertEqual(rec["stamped_description"], VRP_DESCRIPTION)

    def test_round_trip_stamp_reproduces_all_eight_vrp_models_and_outputs(self):
        sums = _load_sha256sums()
        vrp_packaging_path = ROOT / "benchmarks" / "results" / "vrp-packaging.json"
        vrp_packaging = json.loads(vrp_packaging_path.read_text(encoding="utf-8"))[
            "models"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            raw_dir.mkdir()
            staged_dir = tmp_dir / "staged"

            for size, precision in quantize_vrp.VRP_EXPORTS:
                key = f"vrp-{size}-{precision}"
                shipped = ROOT / "models" / f"{key}.onnx"
                model = onnx.load(str(shipped))
                subdir = "vrp-plates" if size in (256, 320) else "vrp-high"
                for prop in model.metadata_props:
                    if prop.key == "description":
                        prop.value = (
                            f"Ultralytics best model trained on "
                            f"/content/{subdir}/vrp.yaml"
                        )
                pre_path = raw_dir / f"{key}.onnx"
                pre_path.write_bytes(model.SerializeToString())

                rec = quantize_vrp.stamp_vrp_file(
                    pre_path, staged_dir / f"{key}.onnx", size, precision
                )
                self.assertIsNone(LOCAL_PATH_RE.search(json.dumps(rec)))
                self.assertTrue(rec["graph_unchanged"])
                self.assertTrue(rec["description_changed"])
                self.assertNotEqual(rec["pre_sha256"], rec["post_sha256"])
                self.assertEqual(
                    (staged_dir / f"{key}.onnx").read_bytes(),
                    shipped.read_bytes(),
                )

                ver = quantize_vrp.verify_vrp_pair(
                    pre_path,
                    shipped,
                    size,
                    precision,
                    expected_sha256=sums[f"models/{key}.onnx"],
                    expected_graph_sha256=vrp_packaging[key]["graph_sha256"],
                )
                self.assertTrue(ver["ok"])
                self.assertTrue(ver["exact_byte_match"])
                self.assertTrue(ver["graph_identical"])
                self.assertTrue(ver["vrp_packaging_graph_sha256_match"])

            # Verify CLI `verify` subcommand across all 8 models
            verify_log = tmp_dir / "verify.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = quantize_vrp.main(
                    [
                        "verify",
                        "--raw-dir",
                        str(raw_dir),
                        "--models-dir",
                        str(ROOT / "models"),
                        "--sha256sums",
                        str(ROOT / "SHA256SUMS"),
                        "--vrp-packaging",
                        str(vrp_packaging_path),
                        "--log",
                        str(verify_log),
                    ]
                )
            self.assertEqual(rc, 0)
            log_text = verify_log.read_text(encoding="utf-8")
            self.assertEqual(buf.getvalue(), log_text)
            self.assertIsNone(LOCAL_PATH_RE.search(log_text))
            log_data = json.loads(log_text)
            self.assertTrue(log_data["all_ok"])
            self.assertEqual(len(log_data["models"]), 8)

            # Verify CLI `stamp` subcommand on one raw model
            stamp_out = tmp_dir / "cli-stamped-256-fp32.onnx"
            stamp_buf = io.StringIO()
            with contextlib.redirect_stdout(stamp_buf):
                stamp_rc = quantize_vrp.main(
                    [
                        "stamp",
                        str(raw_dir / "vrp-256-fp32.onnx"),
                        "--output",
                        str(stamp_out),
                        "--size",
                        "256",
                        "--precision",
                        "fp32",
                    ]
                )
            self.assertEqual(stamp_rc, 0)
            self.assertEqual(
                stamp_out.read_bytes(),
                (ROOT / "models" / "vrp-256-fp32.onnx").read_bytes(),
            )
            self.assertIsNone(LOCAL_PATH_RE.search(stamp_buf.getvalue()))

            # Verify direct script invocation from outside the repository root
            direct_stamp_out = tmp_dir / "direct-stamped-256-fp32.onnx"
            direct_stamp = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training" / "quantize_vrp.py"),
                    "stamp",
                    str(raw_dir / "vrp-256-fp32.onnx"),
                    "--output",
                    str(direct_stamp_out),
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
            self.assertEqual(direct_stamp.returncode, 0, direct_stamp.stderr)
            self.assertEqual(
                direct_stamp_out.read_bytes(),
                (ROOT / "models" / "vrp-256-fp32.onnx").read_bytes(),
            )

            direct_verify = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training" / "quantize_vrp.py"),
                    "verify",
                    "--raw-dir",
                    str(raw_dir),
                    "--models-dir",
                    str(ROOT / "models"),
                    "--sha256sums",
                    str(ROOT / "SHA256SUMS"),
                    "--vrp-packaging",
                    str(vrp_packaging_path),
                ],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(direct_verify.returncode, 0, direct_verify.stderr)
            self.assertTrue(json.loads(direct_verify.stdout)["all_ok"])

            # Bit-for-bit ORT inference parity before vs after stamping
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            rng = np.random.default_rng(17)
            sample = rng.random((1, 3, 256, 256), dtype=np.float32)
            for precision in ("fp32", "int8"):
                pre_sess = ort.InferenceSession(
                    str(raw_dir / f"vrp-256-{precision}.onnx"),
                    opts,
                    providers=["CPUExecutionProvider"],
                )
                post_sess = ort.InferenceSession(
                    str(staged_dir / f"vrp-256-{precision}.onnx"),
                    opts,
                    providers=["CPUExecutionProvider"],
                )
                out_pre = pre_sess.run(["output0"], {"images": sample})[0]
                out_post = post_sess.run(["output0"], {"images": sample})[0]
                self.assertTrue(np.array_equal(out_pre, out_post))

    def test_stamping_safety_guards(self):
        fp32_raw = (ROOT / "models" / "vrp-256-fp32.onnx").read_bytes()
        int8_raw = (ROOT / "models" / "vrp-256-int8.onnx").read_bytes()

        with self.assertRaises(ValueError):
            quantize_vrp.stamp_vrp_bytes(fp32_raw, 256, "int8")
        with self.assertRaises(ValueError):
            quantize_vrp.stamp_vrp_bytes(int8_raw, 256, "fp32")
        with self.assertRaises(ValueError):
            quantize_vrp.stamp_vrp_bytes(fp32_raw, 480, "fp32")
        with self.assertRaises(ValueError):
            quantize_vrp.stamp_vrp_bytes(
                fp32_raw,
                256,
                "fp32",
                description="trained on /content/vrp-plates/vrp.yaml",
            )

        leaked = onnx.load_from_string(fp32_raw)
        extra = leaked.metadata_props.add()
        extra.key = "notes"
        extra.value = "/tmp/private/vrp.yaml"
        with self.assertRaises(ValueError):
            quantize_vrp.stamp_vrp_bytes(leaked.SerializeToString(), 256, "fp32")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.onnx"
            dst = Path(tmp) / "dst.onnx"
            src.write_bytes(fp32_raw)
            dst.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                quantize_vrp.stamp_vrp_file(src, dst, 256, "fp32")
            with self.assertRaises(ValueError):
                quantize_vrp.stamp_vrp_file(src, src, 256, "fp32")

            # verify_vrp_pair reports ok=False on expected hash mismatch
            graph_mismatch = quantize_vrp.verify_vrp_pair(
                src,
                ROOT / "models" / "vrp-256-fp32.onnx",
                256,
                "fp32",
                expected_graph_sha256="0" * 64,
            )
            self.assertFalse(graph_mismatch["ok"])
            self.assertFalse(graph_mismatch["vrp_packaging_graph_sha256_match"])

            source_mismatch = quantize_vrp.verify_vrp_pair(
                src,
                ROOT / "models" / "vrp-256-fp32.onnx",
                256,
                "fp32",
                expected_source_sha256="0" * 64,
            )
            self.assertFalse(source_mismatch["ok"])
            self.assertFalse(source_mismatch["vrp_packaging_source_sha256_match"])

    def test_synthetic_end_to_end_quantization_and_stamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            images_dir = tmp_dir / "vrp" / "train" / "images"
            images_dir.mkdir(parents=True)
            for i in range(4):
                (images_dir / f"{i}.jpg").write_bytes(
                    _jpeg_bytes((320, 240), (40 + i * 30, 80, 120))
                )

            raw_fp32 = _build_synthetic_vrp_fp32(tmp_dir / "256.onnx", size=256)
            out_dir = tmp_dir / "staged"
            payload = quantize_vrp.reproduce_vrp_exports(
                {256: raw_fp32},
                tmp_dir / "vrp",
                out_dir,
                sample_count=4,
                validate_output_shape=False,
            )
            self.assertIsNone(LOCAL_PATH_RE.search(json.dumps(payload)))
            self.assertEqual(set(payload["exports"]), {"vrp-256-fp32", "vrp-256-int8"})

            for key in ("vrp-256-fp32", "vrp-256-int8"):
                rec = payload["exports"][key]
                self.assertTrue(rec["graph_unchanged"])
                self.assertTrue(rec["description_changed"])
                self.assertEqual(rec["stamped_description"], VRP_DESCRIPTION)

            # Verify unstamped path (`stamp=False`) preserves raw bytes & validates contract
            unstamped_dir = tmp_dir / "unstamped"
            unstamped = quantize_vrp.reproduce_vrp_exports(
                {256: raw_fp32},
                tmp_dir / "vrp",
                unstamped_dir,
                stamp=False,
                sample_count=4,
                validate_output_shape=False,
            )
            self.assertFalse(unstamped["stamped"])
            self.assertFalse(
                unstamped["exports"]["vrp-256-fp32"]["description_changed"]
            )
            self.assertIsNone(
                unstamped["exports"]["vrp-256-fp32"]["stamped_description"]
            )
            self.assertEqual(
                (unstamped_dir / "vrp-256-fp32.onnx").read_bytes(),
                raw_fp32.read_bytes(),
            )

            # Partial size set cannot write full VRP SHA256SUMS manifest
            with self.assertRaises(ValueError):
                quantize_vrp.reproduce_vrp_exports(
                    {256: raw_fp32},
                    tmp_dir / "vrp",
                    tmp_dir / "partial-sums",
                    sample_count=4,
                    sha256sums_path=tmp_dir / "partial-sums" / "SHA256SUMS",
                    validate_output_shape=False,
                )

            # Verify DFL Conv stayed FP32 while learned Conv was quantized
            int8_model = onnx.load(str(out_dir / "vrp-256-int8.onnx"))
            onnx.checker.check_model(int8_model, full_check=True)
            producers = {
                out: node
                for node in int8_model.graph.node
                for out in node.output
                if out
            }
            conv_nodes = {
                node.name: node
                for node in int8_model.graph.node
                if node.op_type == "Conv"
            }
            self.assertEqual(
                producers[conv_nodes["/model.0/conv/Conv"].input[1]].op_type,
                "DequantizeLinear",
            )
            self.assertNotIn(conv_nodes[quantize_vrp.DFL_NODE_NAME].input[1], producers)

            # Execute quantized synthetic model on ORT CPU
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(out_dir / "vrp-256-int8.onnx"),
                opts,
                providers=["CPUExecutionProvider"],
            )
            x = np.zeros((1, 3, 256, 256), dtype=np.float32)
            out = sess.run(["output0"], {"images": x})[0]
            self.assertEqual(out.shape, (1, 1, 32, 32))
            self.assertTrue(np.isfinite(out).all())

            # Test ZIP archive source resolution
            zip_path = tmp_dir / "vrp-results.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(raw_fp32, arcname="256.onnx")
            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir()
            resolved = quantize_vrp._resolve_fp32_sources(
                archives=[zip_path], sizes=(256,), extract_dir=extract_dir
            )
            self.assertIn(256, resolved)
            self.assertEqual(resolved[256].read_bytes(), raw_fp32.read_bytes())


if __name__ == "__main__":
    unittest.main()
