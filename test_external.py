"""Tests for external evaluation, exact CIs, COCO size AP, and leakage audit."""

import importlib.util
import io
import json
import math
import re
import tempfile
import unittest
import zipfile
from decimal import Decimal, getcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps

import audit
import external
from detect import ROOT


def _jpeg_bytes(array, quality=95):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _pattern_image(seed, size=(128, 128), grayscale=False):
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    fx = 1.5 + float(rng.uniform(0, 4))
    fy = 1.5 + float(rng.uniform(0, 4))
    px = float(rng.uniform(0, 2 * np.pi))
    py = float(rng.uniform(0, 2 * np.pi))
    base = 127.5 + 85.0 * np.sin(2 * np.pi * fx * x + px) * np.cos(
        2 * np.pi * fy * y + py
    )
    noise = rng.normal(0, 8, size=(h, w))
    ch = np.clip(base + noise, 0, 255).astype(np.uint8)
    if grayscale:
        return np.stack([ch, ch, ch], axis=-1)
    r = ch
    g = np.clip(0.8 * ch + 30.0 * x, 0, 255).astype(np.uint8)
    b = np.clip(0.6 * ch + 60.0 * y, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _stub_runtime(box_xyxy, img_size=(320, 320), score=0.9, side=320):
    """Stub ONNX runtime returning one box in input pixels for square images."""
    w, h = img_size
    scale = side / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (side - a) // 2, (side - b) // 2
    x1, y1, x2, y2 = box_xyxy
    cx = left + ((x1 + x2) / 2.0) * (a / w)
    cy = top + ((y1 + y2) / 2.0) * (b / h)
    bw = (x2 - x1) * (a / w)
    bh = (y2 - y1) * (b / h)
    anchors = sum((side // s) ** 2 for s in (8, 16, 32))
    raw = np.zeros((1, 5, anchors), dtype=np.float32)
    raw[0, :, 0] = [cx, cy, bw, bh, score]
    return SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=(1, 3, side, side))],
        run=lambda *args: [raw],
    )


class ClopperPearsonTests(unittest.TestCase):
    def test_exact_binomial_tails(self):
        getcontext().prec = 50

        def tail_ge(k, n, p):
            pd = Decimal(str(p))
            qd = Decimal(1) - pd
            return sum(
                Decimal(math.comb(n, j)) * (pd**j) * (qd ** (n - j))
                for j in range(k, n + 1)
            )

        def tail_le(k, n, p):
            pd = Decimal(str(p))
            qd = Decimal(1) - pd
            return sum(
                Decimal(math.comb(n, j)) * (pd**j) * (qd ** (n - j))
                for j in range(k + 1)
            )

        for k, n in [(0, 709), (7, 7), (51, 52), (89, 131), (511, 902)]:
            ci = external.clopper_pearson(k, n)
            if k == 0:
                self.assertEqual(ci["low"], 0.0)
            else:
                self.assertAlmostEqual(
                    float(tail_ge(k, n, ci["low"])), 0.025, places=11
                )
            if k == n:
                self.assertEqual(ci["high"], 1.0)
            else:
                self.assertAlmostEqual(
                    float(tail_le(k, n, ci["high"])), 0.025, places=11
                )

    def test_symmetry_and_validation(self):
        a = external.clopper_pearson(13, 50)
        b = external.clopper_pearson(37, 50)
        self.assertAlmostEqual(a["low"], 1.0 - b["high"], places=12)
        self.assertAlmostEqual(a["high"], 1.0 - b["low"], places=12)
        with self.assertRaises(TypeError):
            external.clopper_pearson(True, 10)
        with self.assertRaises(TypeError):
            external.clopper_pearson(1.0, 10)
        for bad in [(-1, 10), (11, 10), (0, 0)]:
            with self.assertRaises(ValueError):
                external.clopper_pearson(*bad)
        for bad_alpha in (0.0, 1.0, -0.1):
            with self.assertRaises(ValueError):
                external.clopper_pearson(1, 2, alpha=bad_alpha)


class AuditTests(unittest.TestCase):
    def test_hamming_matrix_matches_bit_count(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 1 << 63, size=11, dtype=np.uint64)
        b = rng.integers(0, 1 << 63, size=13, dtype=np.uint64)
        mat = audit._hamming_matrix(a, b, chunk=4)
        for i, av in enumerate(a.tolist()):
            for j, bv in enumerate(b.tolist()):
                self.assertEqual(int(mat[i, j]), (av ^ bv).bit_count())

    def test_split_leakage_exact_near_and_equalized_overlap(self):
        img1 = _pattern_image(1, size=(160, 160))
        img2 = _pattern_image(2, size=(160, 160))
        img3 = _pattern_image(3, size=(160, 160))
        img3_eq = np.asarray(
            ImageOps.equalize(Image.fromarray(img3).convert("L")).convert("RGB")
        )
        img2_flip = img2[:, ::-1, :]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cmu_zip = tmp_path / "cmu.zip"
            au_zip = tmp_path / "au.zip"
            vrp_zip = tmp_path / "vrp.zip"

            with zipfile.ZipFile(cmu_zip, "w") as z:
                # train has img1 and img2; valid has flipped img2 + same ts14
                # as img1; test has img3
                z.writestr(
                    "train/images/20221001120000-aaaa_jpg.rf.111.jpg",
                    _jpeg_bytes(img1),
                )
                z.writestr(
                    "train/labels/20221001120000-aaaa_jpg.rf.111.txt",
                    "0 0.5 0.5 0.2 0.1\n",
                )
                z.writestr(
                    "train/images/20221002120000-bbbb_jpg.rf.222.jpg",
                    _jpeg_bytes(img2),
                )
                z.writestr(
                    "train/labels/20221002120000-bbbb_jpg.rf.222.txt",
                    "0 0.5 0.5 0.2 0.1\n",
                )
                z.writestr(
                    "valid/images/20221001120000-cccc_jpg.rf.333.jpg",
                    _jpeg_bytes(img2_flip),
                )
                z.writestr(
                    "valid/labels/20221001120000-cccc_jpg.rf.333.txt",
                    "0 0.5 0.5 0.2 0.1\n",
                )
                z.writestr(
                    "test/images/20221003120000-dddd_jpg.rf.444.jpg",
                    _jpeg_bytes(img3),
                )
                z.writestr(
                    "test/labels/20221003120000-dddd_jpg.rf.444.txt",
                    "0 0.5 0.5 0.25 0.25\n",
                )

            with zipfile.ZipFile(au_zip, "w") as z:
                # AU has equalized copy of CMU test img3 with same stem & box,
                # plus a full-frame grayscale image
                z.writestr(
                    "test/images/20221003120000-dddd_jpg.rf.999.jpg",
                    _jpeg_bytes(img3_eq),
                )
                z.writestr(
                    "test/labels/20221003120000-dddd_jpg.rf.999.txt",
                    "0 0.5 0.5 0.25 0.25\n",
                )
                z.writestr(
                    "test/images/other_crop_jpg.rf.888.jpg",
                    _jpeg_bytes(_pattern_image(4, (160, 160), grayscale=True)),
                )
                z.writestr(
                    "test/labels/other_crop_jpg.rf.888.txt",
                    "0 0.5 0.5 1.0 1.0\n",
                )

            with zipfile.ZipFile(vrp_zip, "w") as z:
                raw_v = _jpeg_bytes(_pattern_image(5, (160, 120)))
                z.writestr("nested/v1.jpg", raw_v)
                z.writestr("nested/v2.jpg", raw_v)  # exact intra duplicate
                coco = {
                    "categories": [{"id": 0, "name": "license_plate"}],
                    "images": [
                        {"id": 1, "file_name": "v1.jpg", "width": 160, "height": 120},
                        {"id": 2, "file_name": "v2.jpg", "width": 160, "height": 120},
                    ],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 0,
                            "bbox": [10, 10, 20, 20],
                            "iscrowd": 0,
                        },
                        {
                            "id": 2,
                            "image_id": 2,
                            "category_id": 0,
                            "bbox": [10, 10, 20, 20],
                            "iscrowd": 0,
                        },
                    ],
                }
                z.writestr("nested/_annotations.coco.json", json.dumps(coco))

            rep = audit.audit_archives(
                cmu_path=cmu_zip, au_path=au_zip, vrp_path=vrp_zip
            )

        # Horizontal flip caught between CMU train and valid
        tv = rep["leakage_audit"]["cmu_inter_split"]["train_vs_valid"]
        self.assertEqual(tv["pearson_hflip_pairs_ge_95"], 1)
        # Same-second prefix caught across train+valid
        ts = rep["leakage_audit"]["cmu_filename_timestamp_groups"]
        self.assertEqual(ts["cross_split_groups"], 1)
        self.assertEqual(ts["valid_images_sharing_ts14_with_train"], 1)
        # Equalized copy of CMU test caught in AU by stem, box IoU, and edge
        ta = rep["leakage_audit"]["cmu_vs_external"]["cmu_test_vs_au"]
        self.assertEqual(ta["shared_source_stems"], 1)
        self.assertEqual(ta["shared_stem_exact_box_matches"], 1)
        self.assertGreater(ta["max_edge_corr"], 0.75)
        # VRP intra duplicate caught
        vi = rep["leakage_audit"]["external_intra_split"]["vrp"]
        self.assertEqual(vi["exact_file_duplicates"], 1)
        self.assertEqual(vi["pearson_pairs_ge_95"], 1)
        # AU geometry counts full-frame and splits under_half vs half_or_more
        self.assertEqual(rep["datasets"]["au"]["all"]["full_frame_boxes"], 1)
        self.assertEqual(rep["datasets"]["au"]["under_half"]["images"], 1)
        self.assertEqual(rep["datasets"]["au"]["half_or_more"]["images"], 1)
        # Anti-leakage: no filenames, export hashes, timestamps, or temp paths
        serialized = json.dumps(rep)
        for forbidden in ("20221001120000", ".rf.111", ".rf.999", "aaaa", "v1.jpg", tmp):
            self.assertNotIn(forbidden, serialized)

    def test_coco_archive_validation(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("img.jpg", _jpeg_bytes(_pattern_image(9, (64, 64))))
            z.writestr(
                "_annotations.coco.json",
                json.dumps(
                    {
                        "categories": [
                            {"id": 0, "name": "a"},
                            {"id": 1, "name": "b"},
                        ],
                        "images": [
                            {"id": 1, "file_name": "img.jpg", "width": 64, "height": 64}
                        ],
                        "annotations": [],
                    }
                ),
            )
        buf.seek(0)
        with zipfile.ZipFile(buf) as z, self.assertRaises(ValueError):
            audit.load_coco_archive(z)


class CommittedReportsTests(unittest.TestCase):
    def test_committed_benchmarks_consistency_and_hygiene(self):
        ext_path = ROOT / "benchmarks" / "external.json"
        aud_path = ROOT / "benchmarks" / "audit.json"
        acc_path = ROOT / "benchmarks" / "accuracy.json"
        ext_text = ext_path.read_text()
        aud_text = aud_path.read_text()

        # No personal paths, filenames, Roboflow export hashes, or raw timestamps
        leak_pattern = re.compile(
            r"/(Users|home)/|[A-Za-z]:\\Users\\|\.rf\.[0-9a-f]{3,}|\b202[0-9]{11}\b"
        )
        self.assertIsNone(leak_pattern.search(ext_text))
        self.assertIsNone(leak_pattern.search(aud_text))

        ext = json.loads(ext_text)
        aud = json.loads(aud_text)
        acc = json.loads(acc_path.read_text())
        digests = external.verify_model_digests()

        self.assertEqual(set(ext["models"].keys()), set(external.MODEL_KEYS))
        for key in external.MODEL_KEYS:
            m = ext["models"][key]
            self.assertEqual(m["sha256"], digests[key])
            external.verify_metric_invariants(m["vrp"], f"{key}.vrp")
            for grp in ("all", "under_half", "half_or_more"):
                g = m["au"][grp]
                external.verify_metric_invariants(g, f"{key}.au.{grp}")
                ci = external.clopper_pearson(g["tp"], g["plates"])
                self.assertAlmostEqual(g["recall_ci95"]["low"], ci["low"], places=12)
                self.assertAlmostEqual(g["recall_ci95"]["high"], ci["high"], places=12)
            for field in ("images", "plates", "tp", "fp", "fn"):
                self.assertEqual(
                    m["au"]["all"][field],
                    m["au"]["under_half"][field] + m["au"]["half_or_more"][field],
                )
            for split in ("valid", "test"):
                c = m["cmu"][split]
                external.verify_metric_invariants(c, f"{key}.cmu.{split}")
                self.assertTrue(c["coco_by_size_available"])
                self.assertEqual(c["coco_by_size"]["small"]["plates"], 0)
                self.assertIsNone(c["coco_by_size"]["small"]["map50_95"])
                self.assertGreater(c["coco_by_size"]["medium"]["map50_95"], 0.0)
                self.assertGreater(c["coco_by_size"]["large"]["map50_95"], 0.0)
                for field, ref_val in acc["models"][key][split].items():
                    if isinstance(ref_val, float):
                        self.assertAlmostEqual(c[field], ref_val, places=12)
                    else:
                        self.assertEqual(c[field], ref_val)

        # Verify audit key invariants
        self.assertEqual(
            aud["leakage_audit"]["cmu_vs_external"]["cmu_train_vs_au"][
                "shared_source_stems"
            ],
            0,
        )
        self.assertEqual(
            aud["leakage_audit"]["cmu_vs_external"]["cmu_test_vs_au"][
                "shared_stem_exact_box_matches"
            ],
            7,
        )
        self.assertEqual(
            aud["leakage_audit"]["cmu_vs_external"]["cmu_all_vs_vrp"][
                "pearson_pairs_ge_95"
            ],
            0,
        )


@unittest.skipUnless(
    importlib.util.find_spec("pycocotools"), "requires pycocotools"
)
class ExternalEvaluatorTests(unittest.TestCase):
    def test_evaluate_metrics_reuses_accuracy_and_computes_coco_by_size(self):
        import accuracy

        samples = [
            # small (20x20=400) matched, medium (50x50=2500) missed
            (
                [[10, 10, 30, 30], [100, 100, 150, 150]],
                [{"score": 0.9, "xyxy": [10, 10, 30, 30]}],
            ),
            # large (120x120=14400) matched
            (
                [[10, 10, 130, 130]],
                [{"score": 0.8, "xyxy": [10, 10, 130, 130]}],
            ),
        ]
        base = accuracy.metrics(samples)
        enriched = external.evaluate_metrics(samples)
        for k, v in base.items():
            self.assertEqual(enriched[k], v)
        self.assertEqual(
            enriched["recall_ci95"], external.clopper_pearson(2, 3)
        )
        self.assertEqual(
            enriched["precision_ci95"], external.clopper_pearson(2, 2)
        )
        sz = enriched["coco_by_size"]
        self.assertEqual(sz["small"]["plates"], 1)
        self.assertEqual(sz["medium"]["plates"], 1)
        self.assertEqual(sz["large"]["plates"], 1)
        self.assertAlmostEqual(sz["small"]["map50_95"], 1.0)
        self.assertAlmostEqual(sz["medium"]["map50_95"], 0.0)
        self.assertAlmostEqual(sz["large"]["map50_95"], 1.0)

        # Empty predictions -> 0.0 for populated buckets, None for empty buckets
        empty = external.evaluate_metrics([([[10, 10, 60, 60]], [])])
        self.assertIsNone(empty["precision_ci95"])
        self.assertIsNone(empty["coco_by_size"]["small"]["map50_95"])
        self.assertEqual(empty["coco_by_size"]["medium"]["map50_95"], 0.0)
        self.assertIsNone(empty["coco_by_size"]["large"]["map50_95"])

    def test_live_au_and_vrp_evaluators_on_synthetic_zips(self):
        # AU synthetic ZIP: one under_half (medium box) + one half_or_more (large box)
        au_buf = io.BytesIO()
        with zipfile.ZipFile(au_buf, "w") as z:
            z.writestr(
                "test/images/a.jpg", _jpeg_bytes(_pattern_image(10, (320, 320)))
            )
            z.writestr("test/labels/a.txt", "0 0.5 0.5 0.2 0.2\n")  # 64x64=4096 (med)
            z.writestr(
                "test/images/b.jpg", _jpeg_bytes(_pattern_image(11, (320, 320)))
            )
            z.writestr("test/labels/b.txt", "0 0.5 0.5 0.8 0.8\n")  # 256x256 (large)
        au_buf.seek(0)
        runtime = _stub_runtime([128, 128, 192, 192], img_size=(320, 320))
        with zipfile.ZipFile(au_buf) as z:
            au_res = external.evaluate_au_model(z, runtime)
        self.assertEqual(au_res["all"]["tp"], 1)
        self.assertEqual(au_res["under_half"]["tp"], 1)
        self.assertEqual(au_res["half_or_more"]["tp"], 0)
        self.assertTrue(au_res["all"]["coco_by_size_available"])
        self.assertAlmostEqual(au_res["all"]["coco_by_size"]["medium"]["map50"], 1.0)
        self.assertAlmostEqual(au_res["all"]["coco_by_size"]["large"]["map50"], 0.0)

        # VRP synthetic COCO ZIP with one duplicate and one CMU-overlapping image
        img_keep = _pattern_image(20, (320, 320))
        img_cmu = _pattern_image(21, (320, 320))
        vrp_buf = io.BytesIO()
        with zipfile.ZipFile(vrp_buf, "w") as z:
            z.writestr("a.jpg", _jpeg_bytes(img_keep))
            z.writestr("b.jpg", _jpeg_bytes(img_keep))  # exact duplicate
            z.writestr("c.jpg", _jpeg_bytes(img_cmu))  # overlaps CMU
            z.writestr(
                "_annotations.coco.json",
                json.dumps(
                    {
                        "categories": [{"id": 0, "name": "license_plate"}],
                        "images": [
                            {"id": 1, "file_name": "a.jpg", "width": 320, "height": 320},
                            {"id": 2, "file_name": "b.jpg", "width": 320, "height": 320},
                            {"id": 3, "file_name": "c.jpg", "width": 320, "height": 320},
                        ],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 1,
                                "category_id": 0,
                                "bbox": [128, 128, 64, 64],
                                "iscrowd": 0,
                            },
                            {
                                "id": 2,
                                "image_id": 2,
                                "category_id": 0,
                                "bbox": [128, 128, 64, 64],
                                "iscrowd": 0,
                            },
                            {
                                "id": 3,
                                "image_id": 3,
                                "category_id": 0,
                                "bbox": [128, 128, 64, 64],
                                "iscrowd": 0,
                            },
                        ],
                    }
                ),
            )
        vrp_buf.seek(0)
        cmu_rec = audit.image_record(
            _jpeg_bytes(img_cmu),
            split="train",
            sort_key="train/images/c.jpg",
            boxes=[[128, 128, 192, 192]],
            rect_boxes=1,
            polygon_boxes=0,
            member_name="train/images/c.jpg",
        )
        with zipfile.ZipFile(vrp_buf) as z:
            vrp_res = external.evaluate_vrp_model(
                z, runtime, cmu_records=[cmu_rec]
            )
        self.assertEqual(vrp_res["images"], 1)
        self.assertEqual(vrp_res["tp"], 1)
        self.assertAlmostEqual(vrp_res["coco_by_size"]["medium"]["map50_95"], 1.0)

    def test_import_rejects_tampered_sha256_or_counts(self):
        digests = external.verify_model_digests()
        block = {
            "images": 10,
            "plates": 10,
            "tp": 8,
            "fp": 2,
            "fn": 2,
            "precision": 0.8,
            "recall": 0.8,
            "f1": 0.8,
            "map50": 0.8,
            "map75": 0.6,
            "map50_95": 0.5,
            "ar100": 0.7,
        }
        half = {**block, "images": 5, "plates": 5, "tp": 4, "fp": 1, "fn": 1}
        payload = {
            "datasets": {"vrp": {}, "au": {}},
            "models": {
                k: {
                    "sha256": digests[k],
                    "vrp": dict(block),
                    "au": {
                        "all": dict(block),
                        "under_half": dict(half),
                        "half_or_more": dict(half),
                    },
                }
                for k in external.MODEL_KEYS
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "existing.json"
            p.write_text(json.dumps(payload))
            rep = external.import_external_results(p, evaluate_cmu=False)
            self.assertEqual(rep["models"]["320-int8"]["vrp"]["tp"], 8)
            self.assertEqual(
                rep["models"]["320-int8"]["vrp"]["recall_ci95"],
                external.clopper_pearson(8, 10),
            )

            # Tamper sha256
            bad_sha = json.loads(json.dumps(payload))
            bad_sha["models"]["320-int8"]["sha256"] = "0" * 64
            p.write_text(json.dumps(bad_sha))
            with self.assertRaises(ValueError):
                external.import_external_results(p, evaluate_cmu=False)

            # Tamper tp + fn != plates
            bad_cnt = json.loads(json.dumps(payload))
            bad_cnt["models"]["320-int8"]["vrp"]["fn"] = 99
            p.write_text(json.dumps(bad_cnt))
            with self.assertRaises(ValueError):
                external.import_external_results(p, evaluate_cmu=False)
