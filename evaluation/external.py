"""Reproducible external dataset evaluation, exact CIs, and COCO size AP.

Reuses ``evaluation.accuracy`` and ``evaluation.audit`` to evaluate the
four shipped ONNX exports (320/256 x INT8/FP32) on:

- Vehicle Registration Plates (VRP) test split (COCO ZIP with
  ``_annotations.coco.json`` and referenced ``.jpg`` files).
- AU Parking v4 test split (YOLOv8 ZIP with ``test/images/*.jpg`` and
  ``test/labels/*.txt`` at archive root).
- CMU Thailand License Plates v1 (YOLOv8 ZIP with ``train/``, ``valid/``, and
  ``test/`` splits), adding exact Clopper-Pearson confidence intervals and
  COCO AP/AR by object size.

Examples (run with pycocotools==2.0.11 installed; keep archives outside repo):

    python -m evaluation external --au /path/to/au-test.zip --vrp /path/to/vrp-test.zip \\
        --cmu /path/to/cmu-v1.zip --output benchmarks/results/external.json

    python -m evaluation external --from-existing /path/to/external-results.json \\
        --au /path/to/au-test.zip --vrp /path/to/vrp-test.zip \\
        --cmu /path/to/cmu-v1.zip --output benchmarks/results/external.json
"""

import argparse
import collections
import contextlib
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from detect import ROOT, detect, session
from evaluation import audit

MODEL_KEYS = ("320-int8", "320-fp32", "256-int8", "256-fp32")
DETECTOR_REV = "a6c28f0"
DETECTOR_URL = f"https://github.com/imsobluu/thai-plate-detector/tree/{DETECTOR_REV}"
SIZE_BUCKETS = ("small", "medium", "large")

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from evaluation import accuracy

    HAS_COCO = True
except ModuleNotFoundError:
    COCO = None
    COCOeval = None
    accuracy = None
    HAS_COCO = False


def _require_coco():
    if not HAS_COCO:
        raise ModuleNotFoundError(
            "pycocotools is required for COCO evaluation; install pycocotools==2.0.11"
        )


def _betacf(a, b, x):
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _invert_betainc(a, b, target):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if type(k) is not int or type(n) is not int:
        raise TypeError("Expected integer counts k and n")
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Expected 0 <= k <= n with n > 0")
    if not 0.0 < alpha < 1.0:
        raise ValueError("Expected alpha in (0, 1)")
    low = 0.0 if k == 0 else _invert_betainc(k, n - k + 1, alpha / 2.0)
    high = 1.0 if k == n else _invert_betainc(k + 1, n - k, 1.0 - alpha / 2.0)
    return {"low": low, "high": high}


def sha256sums(root=ROOT):
    checks = {}
    for line in (Path(root) / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, rel = line.split()
            checks[rel] = digest
    return checks


def verify_model_digests(model_keys=MODEL_KEYS, root=ROOT):
    checks = sha256sums(root)
    digests = {}
    for key in model_keys:
        rel = f"models/plate-{key}.onnx"
        if rel not in checks:
            raise ValueError(f"Missing {rel} in SHA256SUMS")
        actual = hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest()
        if actual != checks[rel]:
            raise ValueError(f"Checksum mismatch for {rel}")
        digests[key] = actual
    return digests


def _ap_at_iou_area(ev, iou_thr, area_idx):
    p = ev.params
    mind = [i for i, m in enumerate(p.maxDets) if m == 100]
    s = ev.eval["precision"]
    if iou_thr is not None:
        t = np.where(iou_thr == p.iouThrs)[0]
        s = s[t]
    s = s[:, :, :, area_idx, mind]
    valid = s[s > -1]
    return -1.0 if len(valid) == 0 else float(np.mean(valid))


def coco_by_size(rows):
    """Compute official COCO bbox AP/AR broken down by small/medium/large."""
    _require_coco()
    images, annotations, predictions = [], [], []
    counts = {bucket: 0 for bucket in SIZE_BUCKETS}
    for i, (truth, boxes) in enumerate(rows, 1):
        images.append({"id": i})
        for target in truth:
            bbox = accuracy.xywh(target)
            area = bbox[2] * bbox[3]
            counts[audit.coco_size_bucket(area)] += 1
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
        for box in boxes:
            predictions.append(
                {
                    "image_id": i,
                    "category_id": 1,
                    "bbox": accuracy.xywh(box["xyxy"]),
                    "score": box["score"],
                }
            )
    if not annotations:
        raise ValueError("AP requires ground-truth plates")

    out = {}
    if not predictions:
        for bucket in SIZE_BUCKETS:
            c = counts[bucket]
            out[bucket] = {
                "plates": c,
                "map50": 0.0 if c else None,
                "map75": 0.0 if c else None,
                "map50_95": 0.0 if c else None,
                "ar100": 0.0 if c else None,
            }
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {
            "images": images,
            "categories": [{"id": 1, "name": "plate"}],
            "annotations": annotations,
        }
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(predictions), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        for area_idx, bucket in enumerate(SIZE_BUCKETS, start=1):
            ap50_95 = float(ev.stats[2 + area_idx])
            ar100 = float(ev.stats[8 + area_idx])
            ap50 = _ap_at_iou_area(ev, 0.5, area_idx)
            ap75 = _ap_at_iou_area(ev, 0.75, area_idx)
            out[bucket] = {
                "plates": counts[bucket],
                "map50": None if ap50 < 0 else ap50,
                "map75": None if ap75 < 0 else ap75,
                "map50_95": None if ap50_95 < 0 else ap50_95,
                "ar100": None if ar100 < 0 else ar100,
            }
    return out


def placeholder_coco_by_size(size_counts):
    return {
        bucket: {
            "plates": int(size_counts[bucket]),
            "map50": None,
            "map75": None,
            "map50_95": None,
            "ar100": None,
        }
        for bucket in SIZE_BUCKETS
    }


def add_uncertainty(metric_dict, *, size_buckets=None, coco_by_size_available=None):
    """Attach exact 95% Clopper-Pearson recall & precision CIs to metrics."""
    tp = int(metric_dict["tp"])
    fp = int(metric_dict["fp"])
    fn = int(metric_dict["fn"])
    plates = int(metric_dict["plates"])
    if tp + fn != plates or plates <= 0:
        raise ValueError("Invalid TP/FN/plates counts")
    enriched = dict(metric_dict)
    enriched["recall_ci95"] = clopper_pearson(tp, plates)
    enriched["precision_ci95"] = clopper_pearson(tp, tp + fp) if (tp + fp) > 0 else None
    if size_buckets is not None:
        enriched["coco_by_size"] = size_buckets
    if coco_by_size_available is not None:
        enriched["coco_by_size_available"] = bool(coco_by_size_available)
    return enriched


def evaluate_metrics(samples):
    """Reuse accuracy.metrics() and add exact CIs and COCO AP/AR by size."""
    _require_coco()
    rows = list(samples)
    base = accuracy.metrics(rows)
    return add_uncertainty(
        base,
        size_buckets=coco_by_size(rows),
        coco_by_size_available=True,
    )


def verify_metric_invariants(metric_dict, label="metrics"):
    required = (
        "images",
        "plates",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "map50",
        "map75",
        "map50_95",
        "ar100",
    )
    for field in required:
        if field not in metric_dict:
            raise ValueError(f"{label}: missing field '{field}'")
        val = metric_dict[field]
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{label}: non-finite value for '{field}'")
    tp, fp, fn, plates = (
        metric_dict["tp"],
        metric_dict["fp"],
        metric_dict["fn"],
        metric_dict["plates"],
    )
    if tp + fn != plates or plates <= 0:
        raise ValueError(f"{label}: tp + fn ({tp + fn}) != plates ({plates})")
    expected_prec = tp / max(1, tp + fp)
    expected_rec = tp / plates
    expected_f1 = 2 * tp / (2 * tp + fp + fn)
    if abs(metric_dict["precision"] - expected_prec) > 1e-12:
        raise ValueError(f"{label}: precision mismatch")
    if abs(metric_dict["recall"] - expected_rec) > 1e-12:
        raise ValueError(f"{label}: recall mismatch")
    if abs(metric_dict["f1"] - expected_f1) > 1e-12:
        raise ValueError(f"{label}: f1 mismatch")


def _yolo_image_widths(z, split):
    names = sorted(
        n
        for n in z.namelist()
        if n.startswith(split + "/images/") and n.endswith(".jpg")
    )
    widths = []
    for name in names:
        with Image.open(io.BytesIO(z.read(name))) as im:
            widths.append(im.width)
    return widths


def evaluate_cmu_model(z, runtime):
    _require_coco()
    return {
        split: evaluate_metrics(accuracy.samples(z, split, runtime))
        for split in ("valid", "test")
    }


def evaluate_au_model(z, runtime):
    _require_coco()
    widths = _yolo_image_widths(z, "test")
    rows = list(accuracy.samples(z, "test", runtime))
    if len(widths) != len(rows):
        raise ValueError("AU image count mismatch")
    under_half = []
    half_or_more = []
    for width, row in zip(widths, rows):
        truth, _ = row
        widest_rel = max(((b[2] - b[0]) / width for b in truth), default=0.0)
        if widest_rel < 0.5:
            under_half.append(row)
        else:
            half_or_more.append(row)
    res = {"all": evaluate_metrics(rows)}
    if under_half:
        res["under_half"] = evaluate_metrics(under_half)
    if half_or_more:
        res["half_or_more"] = evaluate_metrics(half_or_more)
    if "under_half" in res and "half_or_more" in res:
        for field in ("images", "plates", "tp", "fp", "fn"):
            if (
                res["all"][field]
                != res["under_half"][field] + res["half_or_more"][field]
            ):
                raise ValueError(f"AU partition mismatch on '{field}'")
    return res


def coco_samples(
    z,
    runtime,
    *,
    deduplicate=False,
    exclude_gray_hashes=None,
    exclude_pearson_vecs=None,
):
    """Yield (truth_xyxy, detections) from a single-class COCO ZIP archive."""
    ann_member = audit.find_coco_annotation_member(z)
    prefix = ann_member[: -len("_annotations.coco.json")]
    coco = json.loads(z.read(ann_member).decode())
    categories = coco.get("categories") or []
    if len(categories) != 1:
        raise ValueError(
            f"Expected single-category COCO archive, found {len(categories)}"
        )
    cat_id = categories[0]["id"]
    truth = collections.defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            raise ValueError("Crowd annotations are not supported")
        if ann["category_id"] != cat_id:
            raise ValueError(
                f"Unexpected category_id {ann['category_id']}; expected {cat_id}"
            )
        x, y, w, h = map(float, ann["bbox"])
        if w <= 0 or h <= 0:
            raise ValueError("COCO bbox width and height must be positive")
        truth[ann["image_id"]].append([x, y, x + w, y + h])

    seen_gray = set()
    ref_vecs = np.stack(exclude_pearson_vecs) if exclude_pearson_vecs else None
    need_screen = deduplicate or exclude_gray_hashes is not None or ref_vecs is not None
    for img in coco["images"]:
        raw = z.read(prefix + img["file_name"])
        with Image.open(io.BytesIO(raw)) as im:
            if im.size != (img["width"], img["height"]):
                raise ValueError("Image dimensions do not match COCO metadata")
            if need_screen:
                gray = im.convert("L")
                g_sha = hashlib.sha256(gray.tobytes()).hexdigest()
                if deduplicate and g_sha in seen_gray:
                    continue
                seen_gray.add(g_sha)
                if exclude_gray_hashes and g_sha in exclude_gray_hashes:
                    continue
                if ref_vecs is not None:
                    vec = audit._pearson_vec(gray)
                    if float((ref_vecs @ vec).max()) >= 0.95:
                        continue
            boxes = detect(runtime, im, threshold=0.0, max_detections=100)
        yield truth[img["id"]], boxes


def evaluate_vrp_model(z, runtime, *, cmu_records=None):
    _require_coco()
    exclude_hashes = {r.gray_sha for r in cmu_records} if cmu_records else None
    exclude_vecs = [r.pearson_vec for r in cmu_records] if cmu_records else None
    return evaluate_metrics(
        coco_samples(
            z,
            runtime,
            deduplicate=True,
            exclude_gray_hashes=exclude_hashes,
            exclude_pearson_vecs=exclude_vecs,
        )
    )


def _runtime_for(key):
    size_s, precision = key.split("-")
    return session(int(size_s), precision)


def _dataset_caveats(name):
    notes = {
        "vrp": "The country mix is unverified. The evaluator removes exact grayscale repeats and screens against CMU when supplied.",
        "au": "Use the full test score for AU. The two width groups are exploratory. Grayscale preprocessing can conceal source overlap.",
        "cmu": "Validation informed threshold selection. Short test splits yield wide confidence intervals.",
    }
    return [
        notes[name],
        "Use the separate negative controls in benchmarks/historical/comparison.json to assess background errors.",
    ]


def _overlap_summary(audit_report):
    if audit_report is None:
        return None
    leak = audit_report["leakage_audit"]
    summary = {
        "audit_report": "benchmarks/results/audit.json",
        "method": (
            "Exact file/RGB/grayscale SHA-256, Roboflow source stems and box "
            "IoU (>= 0.999), 32x32 grayscale Pearson correlation (>= 0.95, "
            "normal and horizontally flipped), contrast-resilient 32x32 "
            "gradient-edge correlation (>= 0.75), and 63-bit DCT pHash "
            "(Hamming <= 4)."
        ),
    }
    if "cmu_vs_external" in leak:
        for key in (
            "cmu_all_vs_au",
            "cmu_train_vs_au",
            "cmu_valid_vs_au",
            "cmu_test_vs_au",
            "cmu_all_vs_vrp",
        ):
            if key in leak["cmu_vs_external"]:
                c = leak["cmu_vs_external"][key]
                summary[key] = {
                    "exact_grayscale_matches": c["exact_grayscale_matches"],
                    "shared_source_stems": c["shared_source_stems"],
                    "shared_stem_exact_box_matches": c["shared_stem_exact_box_matches"],
                    "shared_ts14_timestamps": c["shared_ts14_timestamps"],
                    "pearson_pairs_ge_95": c["pearson_pairs_ge_95"],
                    "pearson_hflip_pairs_ge_95": c["pearson_hflip_pairs_ge_95"],
                    "edge_pairs_ge_75": c["edge_pairs_ge_75"],
                    "phash_pairs_le_4": c["phash_pairs_le_4"],
                    "max_pearson": c["max_pearson"],
                    "max_edge_corr": c["max_edge_corr"],
                }
    if "external_intra_split" in leak:
        for ds_key, intra in leak["external_intra_split"].items():
            summary[f"{ds_key}_intra_split"] = {
                "exact_grayscale_duplicates": intra["exact_grayscale_duplicates"],
                "pearson_pairs_ge_95": intra["pearson_pairs_ge_95"],
                "pearson_ge_95_clusters": intra["pearson_ge_95_clusters"],
                "pearson_ge_95_excess_images": intra["pearson_ge_95_excess_images"],
                "pearson_ge_95_earlier_matches_sorted": intra[
                    "pearson_ge_95_earlier_matches_sorted"
                ],
                "phash_pairs_le_4": intra["phash_pairs_le_4"],
            }
    summary["note"] = (
        "Compare source stems and box geometry as well as pixel statistics. "
        "Image processing can hide duplicates. A negative screen cannot prove independence."
    )
    return summary


def import_external_results(
    existing_path,
    *,
    au_path=None,
    vrp_path=None,
    cmu_path=None,
    model_keys=MODEL_KEYS,
    evaluate_cmu=True,
    root=ROOT,
):
    """Build benchmarks/results/external.json from verified external-results.json.

    Validates model SHA-256 digests, metric arithmetic, and archive metadata
    without re-running external AU/VRP inference. Optionally runs live CMU
    evaluation to populate CMU COCO AP by size and exact recall CIs.
    """
    existing = json.loads(Path(existing_path).read_text())
    digests = verify_model_digests(model_keys, root=root)

    audit_report = None
    if any(p is not None for p in (cmu_path, au_path, vrp_path)):
        audit_report = audit.audit_archives(
            cmu_path=cmu_path, au_path=au_path, vrp_path=vrp_path
        )

    # Cross-check archive digests and counts against imported results when given
    if vrp_path is not None:
        vrp_sha = audit_report["provenance"]["vrp"]["archive_sha256"]
        expected_vrp_sha = existing["datasets"]["vrp"].get("sha256")
        if expected_vrp_sha and vrp_sha != expected_vrp_sha:
            raise ValueError(
                f"VRP archive SHA-256 {vrp_sha} != expected {expected_vrp_sha}"
            )
    if au_path is not None:
        au_geom = audit_report["datasets"]["au"]
        sample_au = existing["models"][model_keys[0]]["au"]
        for grp in ("all", "under_half", "half_or_more"):
            if au_geom[grp]["images"] != sample_au[grp]["images"]:
                raise ValueError(f"AU '{grp}' image count mismatch vs archive")
            if au_geom[grp]["plates"] != sample_au[grp]["plates"]:
                raise ValueError(f"AU '{grp}' plate count mismatch vs archive")
    if vrp_path is not None:
        vrp_geom = audit_report["datasets"]["vrp"]["all"]
        sample_vrp = existing["models"][model_keys[0]]["vrp"]
        if (
            vrp_geom["images"] != sample_vrp["images"]
            or vrp_geom["plates"] != sample_vrp["plates"]
        ):
            raise ValueError("VRP image/plate count mismatch vs archive")

    # Optional live CMU evaluation (fast: 59 images per model)
    cmu_results = {}
    if cmu_path is not None and evaluate_cmu:
        _require_coco()
        with zipfile.ZipFile(cmu_path) as z:
            for key in model_keys:
                cmu_results[key] = evaluate_cmu_model(z, _runtime_for(key))
        acc_path = Path(root) / "benchmarks" / "results" / "accuracy.json"
        if acc_path.exists():
            acc_ref = json.loads(acc_path.read_text())["models"]
            for key in model_keys:
                if key not in acc_ref:
                    continue
                for split in ("valid", "test"):
                    for field, ref_val in acc_ref[key][split].items():
                        got = cmu_results[key][split][field]
                        if isinstance(ref_val, float):
                            if abs(got - ref_val) > 1e-12:
                                raise ValueError(
                                    f"CMU {key}.{split}.{field} diverged from benchmarks/results/accuracy.json"
                                )
                        elif got != ref_val:
                            raise ValueError(
                                f"CMU {key}.{split}.{field} diverged from benchmarks/results/accuracy.json"
                            )

    models_out = {}
    for key in model_keys:
        src = existing["models"][key]
        if src["sha256"] != digests[key]:
            raise ValueError(
                f"Imported model {key} sha256 {src['sha256']} != SHA256SUMS {digests[key]}"
            )

        au_in = src["au"]
        for grp in ("all", "under_half", "half_or_more"):
            verify_metric_invariants(au_in[grp], f"{key}.au.{grp}")
        for field in ("images", "plates", "tp", "fp", "fn"):
            if (
                au_in["all"][field]
                != au_in["under_half"][field] + au_in["half_or_more"][field]
            ):
                raise ValueError(f"{key}.au partition mismatch on '{field}'")
        verify_metric_invariants(src["vrp"], f"{key}.vrp")

        au_out = {}
        for grp in ("all", "under_half", "half_or_more"):
            sz = (
                placeholder_coco_by_size(
                    audit_report["datasets"]["au"][grp]["coco_size_counts"]
                )
                if audit_report and "au" in audit_report["datasets"]
                else None
            )
            au_out[grp] = add_uncertainty(
                au_in[grp],
                size_buckets=sz,
                coco_by_size_available=False,
            )

        vrp_sz = (
            placeholder_coco_by_size(
                audit_report["datasets"]["vrp"]["all"]["coco_size_counts"]
            )
            if audit_report and "vrp" in audit_report["datasets"]
            else None
        )
        vrp_out = add_uncertainty(
            src["vrp"],
            size_buckets=vrp_sz,
            coco_by_size_available=False,
        )

        entry = {"sha256": digests[key], "vrp": vrp_out, "au": au_out}
        if key in cmu_results:
            entry["cmu"] = cmu_results[key]
        models_out[key] = entry

    datasets_meta = _build_dataset_metadata(
        audit_report=audit_report,
        existing_datasets=existing.get("datasets"),
        include_vrp=True,
        include_au=True,
        include_cmu=(cmu_path is not None and evaluate_cmu),
    )

    limitations = [
        (
            "AU and VRP aggregate metrics in this report are imported and "
            "verified from the existing external-results.json snapshot "
            "(matching the shipped SHA256SUMS digests) without re-running "
            "external inference; per-size COCO AP/AR for AU and VRP are "
            "therefore null here (while ground-truth plate counts by COCO "
            "size bucket are exact). Run python -m evaluation external directly with --au "
            "and --vrp (without --from-existing) to populate live per-size "
            "COCO AP/AR on AU and VRP."
        ),
        (
            "CMU valid and test metrics (including live COCO AP/AR by size) "
            "are evaluated directly via evaluation/accuracy.py on local CMU v1 and match "
            "benchmarks/results/accuracy.json exactly; CMU has zero COCO-small plates."
        ),
        (
            "These plate datasets are unsuitable for estimating deployment false alarms. "
            "See benchmarks/historical/comparison.json for negative controls."
        ),
        (
            "Exact two-sided 95% Clopper-Pearson confidence intervals assume "
            "independent plate trials; multi-plate images and retained "
            "near-duplicate clusters can introduce within-group correlation."
        ),
        (
            "The default CLI top-3 detection limit caps fixed-cutoff recall "
            "on images with more than 3 plates (1 image in VRP with 4 plates; "
            "2 images in AU under_half with 4 and 6 plates)."
        ),
    ]

    return {
        "detector": existing.get("detector", DETECTOR_URL),
        "source_mode": "verified_external_import_with_live_cmu"
        if cmu_results
        else "verified_external_import",
        "protocol": (
            "CPU-only ONNX Runtime accuracy evaluation, no retraining or "
            "threshold retuning. COCO single-class bbox AP and AR with "
            "score > 0 and maxDets 100 (overall and by COCO area bucket: "
            "small < 32^2 px^2, medium [32^2, 96^2) px^2, large >= 96^2 px^2 "
            "where live predictions are available). Precision, recall, and F1 "
            "at CLI defaults: score > 0.05, top 3 detections, greedy "
            "one-to-one IoU >= 0.50. Both use NMS IoU <= 0.45. Uncertainty "
            "intervals are exact two-sided 95% Clopper-Pearson binomial CIs "
            "(precision_ci95 is null when tp + fp == 0). Values are fractions."
        ),
        "reproduce": {
            "full_live_evaluation": (
                "python -m evaluation external --au /path/to/au-test.zip "
                "--vrp /path/to/vrp-test.zip --cmu /path/to/cmu-v1.zip "
                "--output benchmarks/results/external.json"
            ),
            "verified_import_plus_cmu": (
                "python -m evaluation external --from-existing /path/to/external-results.json "
                "--au /path/to/au-test.zip --vrp /path/to/vrp-test.zip "
                "--cmu /path/to/cmu-v1.zip --output benchmarks/results/external.json"
            ),
            "leakage_audit": (
                "python -m evaluation audit --cmu /path/to/cmu-v1.zip "
                "--au /path/to/au-test.zip --vrp /path/to/vrp-test.zip "
                "--output benchmarks/results/audit.json"
            ),
        },
        "overlap_screen": _overlap_summary(audit_report)
        or existing.get("overlap_screen"),
        "datasets": datasets_meta,
        "models": models_out,
        "limitations": limitations,
    }


def _build_dataset_metadata(
    *,
    audit_report,
    existing_datasets=None,
    include_vrp=False,
    include_au=False,
    include_cmu=False,
):
    datasets_meta = {}
    prov = audit_report["provenance"] if audit_report else {}
    geom = audit_report["datasets"] if audit_report else {}

    if include_vrp:
        meta = dict(audit.PROVENANCE["vrp"])
        if "vrp" in prov:
            meta["archive_sha256"] = prov["vrp"]["archive_sha256"]
            meta["content_sha256"] = prov["vrp"]["content_sha256"]
        elif (
            existing_datasets
            and "vrp" in existing_datasets
            and "sha256" in existing_datasets["vrp"]
        ):
            meta["archive_sha256"] = existing_datasets["vrp"]["sha256"]
        if "vrp" in geom:
            g = geom["vrp"]["all"]
            meta["images"] = g["images"]
            meta["plates"] = g["plates"]
            meta["empty_images"] = g["empty_images"]
            meta["coco_size_counts"] = g["coco_size_counts"]
        meta["caveats"] = _dataset_caveats("vrp")
        datasets_meta["vrp"] = meta

    if include_au:
        meta = dict(audit.PROVENANCE["au"])
        if "au" in prov:
            meta["archive_sha256"] = prov["au"]["archive_sha256"]
            meta["content_sha256"] = prov["au"]["content_sha256"]
        if "au" in geom:
            g_all = geom["au"]["all"]
            meta["images"] = g_all["images"]
            meta["plates"] = g_all["plates"]
            meta["empty_images"] = g_all["empty_images"]
            meta["full_frame_boxes"] = g_all["full_frame_boxes"]
            meta["polygon_boxes"] = g_all["polygon_boxes"]
            meta["coco_size_counts"] = g_all["coco_size_counts"]
            meta["groups"] = {
                grp: {
                    "images": geom["au"][grp]["images"],
                    "plates": geom["au"][grp]["plates"],
                    "coco_size_counts": geom["au"][grp]["coco_size_counts"],
                }
                for grp in ("under_half", "half_or_more")
            }
        meta["caveats"] = _dataset_caveats("au")
        datasets_meta["au"] = meta

    if include_cmu:
        meta = dict(audit.PROVENANCE["cmu"])
        if "cmu" in prov:
            meta["archive_sha256"] = prov["cmu"]["archive_sha256"]
            meta["content_sha256"] = prov["cmu"]["content_sha256"]
        if "cmu" in geom:
            meta["splits"] = {
                sp: {
                    "images": geom["cmu"][sp]["images"],
                    "plates": geom["cmu"][sp]["plates"],
                    "empty_images": geom["cmu"][sp]["empty_images"],
                    "coco_size_counts": geom["cmu"][sp]["coco_size_counts"],
                }
                for sp in ("train", "valid", "test")
            }
        meta["caveats"] = _dataset_caveats("cmu")
        datasets_meta["cmu"] = meta

    return datasets_meta


def evaluate_archives(
    *,
    au_path=None,
    vrp_path=None,
    cmu_path=None,
    model_keys=MODEL_KEYS,
    screen_vrp_against_cmu=True,
    root=ROOT,
):
    """Run live CPU evaluation across local ZIP archives."""
    _require_coco()
    if au_path is None and vrp_path is None and cmu_path is None:
        raise ValueError("Provide at least one archive (--au, --vrp, or --cmu)")

    digests = verify_model_digests(model_keys, root=root)
    audit_report = audit.audit_archives(
        cmu_path=cmu_path, au_path=au_path, vrp_path=vrp_path
    )

    cmu_records = None
    if cmu_path is not None and vrp_path is not None and screen_vrp_against_cmu:
        with zipfile.ZipFile(cmu_path) as zc:
            cmu_records = [
                r
                for sp in ("train", "valid", "test")
                for r in audit.load_yolo_split(zc, sp)
            ]

    models_out = {}
    for key in model_keys:
        runtime = _runtime_for(key)
        entry = {"sha256": digests[key]}
        if vrp_path is not None:
            with zipfile.ZipFile(vrp_path) as zv:
                entry["vrp"] = evaluate_vrp_model(zv, runtime, cmu_records=cmu_records)
        if au_path is not None:
            with zipfile.ZipFile(au_path) as za:
                entry["au"] = evaluate_au_model(za, runtime)
        if cmu_path is not None:
            with zipfile.ZipFile(cmu_path) as zc:
                entry["cmu"] = evaluate_cmu_model(zc, runtime)
        models_out[key] = entry

    datasets_meta = _build_dataset_metadata(
        audit_report=audit_report,
        include_vrp=(vrp_path is not None),
        include_au=(au_path is not None),
        include_cmu=(cmu_path is not None),
    )

    return {
        "detector": DETECTOR_URL,
        "source_mode": "live_evaluation",
        "protocol": (
            "CPU-only ONNX Runtime accuracy evaluation, no retraining or "
            "threshold retuning. COCO single-class bbox AP and AR with "
            "score > 0 and maxDets 100 (overall and by COCO area bucket: "
            "small < 32^2 px^2, medium [32^2, 96^2) px^2, large >= 96^2 px^2). "
            "Precision, recall, and F1 at CLI defaults: score > 0.05, top 3 "
            "detections, greedy one-to-one IoU >= 0.50. Both use NMS "
            "IoU <= 0.45. Uncertainty intervals are exact two-sided 95% "
            "Clopper-Pearson binomial CIs (precision_ci95 is null when "
            "tp + fp == 0). Values are fractions."
        ),
        "reproduce": {
            "full_live_evaluation": (
                "python -m evaluation external --au /path/to/au-test.zip "
                "--vrp /path/to/vrp-test.zip --cmu /path/to/cmu-v1.zip "
                "--output benchmarks/results/external.json"
            ),
            "leakage_audit": (
                "python -m evaluation audit --cmu /path/to/cmu-v1.zip "
                "--au /path/to/au-test.zip --vrp /path/to/vrp-test.zip "
                "--output benchmarks/results/audit.json"
            ),
        },
        "overlap_screen": _overlap_summary(audit_report),
        "datasets": datasets_meta,
        "models": models_out,
        "limitations": [
            (
                "These plate datasets are unsuitable for estimating deployment false alarms. "
                "See the separate negative controls in benchmarks/historical/comparison.json."
            ),
            (
                "Exact two-sided 95% Clopper-Pearson confidence intervals "
                "assume independent plate trials; multi-plate images and "
                "retained near-duplicate clusters can introduce within-group "
                "correlation."
            ),
            (
                "The default CLI top-3 detection limit caps fixed-cutoff "
                "recall on images with more than 3 plates."
            ),
        ],
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "--au", type=Path, help="Path to local AU Parking v4 test YOLOv8 ZIP"
    )
    parser.add_argument("--vrp", type=Path, help="Path to local VRP test COCO ZIP")
    parser.add_argument("--cmu", type=Path, help="Path to local CMU v1 YOLOv8 ZIP")
    parser.add_argument(
        "--from-existing",
        type=Path,
        help=(
            "Import and verify AU/VRP results from an existing "
            "external-results.json without re-running external inference"
        ),
    )
    parser.add_argument(
        "--skip-cmu-eval",
        action="store_true",
        help="When using --from-existing with --cmu, skip live CMU inference",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=list(MODEL_KEYS),
        help="Subset of model exports to include (default: all four)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path (defaults to stdout)",
    )
    args = parser.parse_args(argv)
    model_keys = tuple(args.models)

    if args.from_existing is not None:
        report = import_external_results(
            args.from_existing,
            au_path=args.au,
            vrp_path=args.vrp,
            cmu_path=args.cmu,
            model_keys=model_keys,
            evaluate_cmu=not args.skip_cmu_eval,
        )
    else:
        report = evaluate_archives(
            au_path=args.au,
            vrp_path=args.vrp,
            cmu_path=args.cmu,
            model_keys=model_keys,
        )

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
