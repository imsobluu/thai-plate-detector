"""Compute IoU >= 0.50 precision-recall curves and fixed-cutoff sweeps for VRP exports.

Uses fast vectorized candidate filtering and greedy NMS matching the published
``detect.py`` preprocessing and postprocessing contract without modifying
``detect.py``. Fixed score cutoffs are reported descriptively on the test split
with no threshold tuning.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from audit import find_coco_annotation_member
from detect import FAMILIES, ROOT, session
from external import clopper_pearson, sha256sums

VRP_SIZES = FAMILIES["vrp"]
PRECISIONS = ("int8", "fp32")
VRP_KEYS = tuple(
    f"vrp-{size}-{precision}" for size in VRP_SIZES for precision in PRECISIONS
)
DEFAULT_CUTOFFS = (
    0.01,
    0.02,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
)
IOU_MATCH_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.45
PR_MAX_DETECTIONS = 100
CLI_MAX_DETECTIONS = 3
VERIFIED_CUTOFF = 0.05
RECALL_GRID_101 = tuple(round(i / 100.0, 2) for i in range(101))


def letterbox_tensor(image, size):
    """Build the float32 NCHW letterboxed tensor matching ``detect.detect``."""
    w, h = image.size
    scale = size / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - a) // 2, (size - b) // 2
    frame = Image.new("RGB", (size, size), (114, 114, 114))
    frame.paste(
        image.convert("RGB").resize((a, b), Image.Resampling.BILINEAR), (left, top)
    )
    x = np.ascontiguousarray(
        np.asarray(frame).transpose(2, 0, 1)[None], dtype=np.float32
    )
    x *= np.float32(1 / 255)
    return x, (w, h, a, b, left, top)


def filter_candidates(
    output,
    width,
    height,
    size,
    *,
    threshold=0.0,
    max_detections=PR_MAX_DETECTIONS,
    nms_iou=NMS_IOU_THRESHOLD,
    geometry=None,
):
    """Vectorized candidate filtering and greedy NMS matching ``detect.detect``."""
    if type(max_detections) is not int or not 1 <= max_detections <= 100:
        raise ValueError("Expected a detection limit from 1 to 100")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    expected_anchors = sum((size // s) ** 2 for s in (8, 16, 32))
    if output.shape != (1, 5, expected_anchors) or not np.isfinite(output).all():
        raise ValueError("Invalid detector output")

    if geometry is None:
        scale = size / max(width, height)
        a, b = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (size - a) // 2, (size - b) // 2
    else:
        width, height, a, b, left, top = geometry

    scores = output[0, 4]
    keep = np.flatnonzero(scores > threshold)
    if keep.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = scores[keep]
    raw = output[0, :4][:, keep].T
    offset = np.array([left, top, 0.0, 0.0], dtype=np.float64)
    denom = np.array([a, b, a, b], dtype=np.float64)
    boxes = (raw - offset) / denom

    cx = boxes[:, 0]
    cy = boxes[:, 1]
    bw = boxes[:, 2]
    bh = boxes[:, 3]
    x1 = np.maximum(0.0, cx - bw / 2.0) * width
    y1 = np.maximum(0.0, cy - bh / 2.0) * height
    x2 = np.minimum(1.0, cx + bw / 2.0) * width
    y2 = np.minimum(1.0, cy + bh / 2.0) * height

    pos = (x2 > x1) & (y2 > y1)
    if not np.any(pos):
        return np.empty((0,), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    sub_scores = sub_scores[pos]
    x1, y1, x2, y2 = x1[pos], y1[pos], x2[pos], y2[pos]
    order = np.argsort(-sub_scores, kind="stable")
    areas = (x2 - x1) * (y2 - y1)

    kept = []
    while order.size > 0 and len(kept) < max_detections:
        i = int(order[0])
        kept.append(i)
        if order.size == 1 or len(kept) == max_detections:
            break
        rest = order[1:]
        iw = np.maximum(
            0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        )
        ih = np.maximum(
            0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        )
        inter = iw * ih
        iou = inter / np.maximum(1e-12, areas[i] + areas[rest] - inter)
        order = rest[iou <= nms_iou]

    k = np.asarray(kept, dtype=np.intp)
    return (
        sub_scores[k].astype(np.float64),
        np.stack([x1[k], y1[k], x2[k], y2[k]], axis=1),
    )


def detect_fast(runtime, image, threshold=0.05, *, max_detections=CLI_MAX_DETECTIONS):
    """Run ``runtime`` on ``image`` using vectorized candidate filtering."""
    size = runtime.get_inputs()[0].shape[2]
    x, geom = letterbox_tensor(image, size)
    output = runtime.run(["output0"], {"images": x})[0]
    scores, boxes = filter_candidates(
        output,
        geom[0],
        geom[1],
        size,
        threshold=threshold,
        max_detections=max_detections,
        geometry=geom,
    )
    return [
        {"score": float(s), "xyxy": [float(c) for c in b]}
        for s, b in zip(scores, boxes)
    ]


def match_image_detections(
    truth_boxes, det_scores, det_boxes, *, iou_threshold=IOU_MATCH_THRESHOLD
):
    """Greedy one-to-one matching in descending score order at ``IoU >= iou_threshold``.

    Because detections are already sorted descending by score, greedy per-image
    matching produces identical TP/FP assignments for any prefix ``rank < k``
    and any score cutoff ``score > threshold``.
    """
    m = len(det_scores)
    if m == 0:
        return np.empty((0,), dtype=np.int8)
    g = len(truth_boxes)
    if g == 0:
        return np.zeros((m,), dtype=np.int8)

    gt = np.asarray(truth_boxes, dtype=np.float64)
    gt_areas = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    dt_areas = (det_boxes[:, 2] - det_boxes[:, 0]) * (
        det_boxes[:, 3] - det_boxes[:, 1]
    )

    iw = np.maximum(
        0.0,
        np.minimum(det_boxes[:, None, 2], gt[None, :, 2])
        - np.maximum(det_boxes[:, None, 0], gt[None, :, 0]),
    )
    ih = np.maximum(
        0.0,
        np.minimum(det_boxes[:, None, 3], gt[None, :, 3])
        - np.maximum(det_boxes[:, None, 1], gt[None, :, 1]),
    )
    inter = iw * ih
    ious = inter / np.maximum(1e-12, dt_areas[:, None] + gt_areas[None, :] - inter)

    matched_gt = np.zeros((g,), dtype=bool)
    is_tp = np.zeros((m,), dtype=np.int8)
    for r in range(m):
        row = np.where(matched_gt, -1.0, ious[r])
        best = int(np.argmax(row))
        if row[best] >= iou_threshold:
            matched_gt[best] = True
            is_tp[r] = 1
    return is_tp


def _cutoff_counts(scores, is_tp, total_plates, mask, *, with_ci=True):
    tp = int(is_tp[mask].sum())
    n_det = int(mask.sum())
    fp = n_det - tp
    fn = total_plates - tp
    precision = tp / max(1, tp + fp)
    recall = tp / total_plates
    f1 = 2 * tp / (2 * tp + fp + fn)
    entry = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if with_ci:
        entry["recall_ci95"] = clopper_pearson(tp, total_plates)
        entry["precision_ci95"] = (
            clopper_pearson(tp, tp + fp) if (tp + fp) > 0 else None
        )
    return entry


def _sample_empirical_pr(sc_sorted, tps, fps, total_plates, cutoffs):
    """Extract compact, exact empirical PR points preserving all operating detail."""
    n = len(sc_sorted)
    if n == 0:
        return []
    rc = tps / float(total_plates)
    pr = tps / np.maximum(1, tps + fps).astype(np.float64)
    max_tp = int(tps[-1])
    first_max_tp = int(np.searchsorted(tps, max_tp, side="left")) if max_tp > 0 else 0

    must_keep = {0, n - 1, first_max_tp}
    for c in cutoffs:
        above = int(np.searchsorted(-sc_sorted, -c, side="left"))
        if above > 0:
            must_keep.add(above - 1)

    selected = []
    last_r = -1.0
    last_p = -1.0
    for k in range(n):
        r = float(rc[k])
        p = float(pr[k])
        keep = k in must_keep
        if not keep:
            if int(tps[k]) < max_tp:
                if r >= 0.85 and p >= 0.70:
                    keep = abs(r - last_r) >= 0.002 or abs(p - last_p) >= 0.002
                elif p >= 0.50:
                    keep = abs(r - last_r) >= 0.025 or abs(p - last_p) >= 0.003
                else:
                    keep = abs(r - last_r) >= 0.005 or abs(p - last_p) >= 0.025
            else:
                keep = abs(p - last_p) >= 0.03
        if keep:
            selected.append(
                {
                    "recall": r,
                    "precision": p,
                    "score": float(sc_sorted[k]),
                    "tp": int(tps[k]),
                    "fp": int(fps[k]),
                }
            )
            last_r = r
            last_p = p
    return selected


def compute_pr_and_sweep(
    scores, is_tp, ranks, total_plates, *, cutoffs=DEFAULT_CUTOFFS
):
    """Compute IoU >= 0.50 PR curves, AP@50 summaries, and fixed-cutoff sweep."""
    if total_plates <= 0:
        raise ValueError("PR evaluation requires at least one ground-truth plate")
    scores = np.asarray(scores, dtype=np.float64)
    is_tp = np.asarray(is_tp, dtype=np.int8)
    ranks = np.asarray(ranks, dtype=np.int32)
    if not (len(scores) == len(is_tp) == len(ranks)):
        raise ValueError("Detection arrays must have equal length")

    cutoffs = tuple(sorted(float(c) for c in cutoffs))
    if scores.size == 0:
        precision_101 = [0.0] * 101
        ap50_101 = 0.0
        ap50_exact = 0.0
        pr_curve = []
    else:
        order = np.argsort(-scores, kind="mergesort")
        sc_sorted = scores[order]
        tp_sorted = is_tp[order]
        tps = np.cumsum(tp_sorted, dtype=np.int64)
        fps = np.cumsum(1 - tp_sorted, dtype=np.int64)
        rc = tps / float(total_plates)
        pr = tps / (tps + fps + np.spacing(1))
        pr_env = np.maximum.accumulate(pr[::-1])[::-1]

        rec_grid = np.linspace(0.0, 1.0, 101)
        inds = np.searchsorted(rc, rec_grid, side="left")
        precision_101 = [
            float(pr_env[pi]) if pi < len(pr_env) else 0.0 for pi in inds
        ]
        ap50_101 = float(np.mean(precision_101))

        mrec = np.concatenate(([0.0], rc, [1.0]))
        mpre = np.concatenate(([0.0], pr, [0.0]))
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        change = np.flatnonzero(mrec[1:] != mrec[:-1])
        ap50_exact = float(
            np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1])
        )
        pr_curve = _sample_empirical_pr(sc_sorted, tps, fps, total_plates, cutoffs)

    sweep = []
    top3_mask = ranks < CLI_MAX_DETECTIONS
    for cutoff in cutoffs:
        above = scores > cutoff
        cli = _cutoff_counts(scores, is_tp, total_plates, top3_mask & above, with_ci=True)
        top100 = _cutoff_counts(scores, is_tp, total_plates, above, with_ci=False)
        sweep.append({"threshold": cutoff, **cli, "top100": top100})

    max_tp_100 = int(is_tp.sum())
    max_tp_3 = int(is_tp[top3_mask].sum())
    return {
        "detections_total": int(scores.size),
        "max_recall_100": max_tp_100 / float(total_plates),
        "max_recall_3": max_tp_3 / float(total_plates),
        "ap50_101": ap50_101,
        "ap50_exact": ap50_exact,
        "precision_envelope_101": precision_101,
        "pr_curve": pr_curve,
        "sweep": sweep,
    }


def _load_coco_archive_index(z):
    ann_member = find_coco_annotation_member(z)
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
    return prefix, coco["images"], truth


def _evaluate_size_pair(archive_path, size, cutoffs, digests):
    """Evaluate both INT8 and FP32 VRP models at ``size``, sharing preprocessing."""
    runtimes = {p: session(size, p, family="vrp") for p in PRECISIONS}
    buffers = {p: ([], [], []) for p in PRECISIONS}
    total_plates = 0

    with zipfile.ZipFile(archive_path) as z:
        prefix, images, truth = _load_coco_archive_index(z)
        for img in images:
            gt = truth[img["id"]]
            total_plates += len(gt)
            raw = z.read(prefix + img["file_name"])
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (img["width"], img["height"]):
                    raise ValueError("Image dimensions do not match COCO metadata")
                x, geom = letterbox_tensor(im, size)
            for p in PRECISIONS:
                output = runtimes[p].run(["output0"], {"images": x})[0]
                det_scores, det_boxes = filter_candidates(
                    output,
                    geom[0],
                    geom[1],
                    size,
                    threshold=0.0,
                    max_detections=PR_MAX_DETECTIONS,
                    geometry=geom,
                )
                is_tp = match_image_detections(gt, det_scores, det_boxes)
                s_buf, tp_buf, r_buf = buffers[p]
                if det_scores.size:
                    s_buf.append(det_scores)
                    tp_buf.append(is_tp)
                    r_buf.append(np.arange(det_scores.size, dtype=np.int32))
        image_count = len(images)

    out = {}
    for p in PRECISIONS:
        key = f"vrp-{size}-{p}"
        s_buf, tp_buf, r_buf = buffers[p]
        scores = np.concatenate(s_buf) if s_buf else np.empty((0,), dtype=np.float64)
        is_tp = np.concatenate(tp_buf) if tp_buf else np.empty((0,), dtype=np.int8)
        ranks = np.concatenate(r_buf) if r_buf else np.empty((0,), dtype=np.int32)
        metrics = compute_pr_and_sweep(
            scores, is_tp, ranks, total_plates, cutoffs=cutoffs
        )
        out[key] = {
            "sha256": digests[key],
            "size": size,
            "precision": p,
            "images": image_count,
            "plates": total_plates,
            **metrics,
        }
    return image_count, total_plates, out


def verify_vrp_digests(root=ROOT):
    checks = sha256sums(root)
    digests = {}
    for key in VRP_KEYS:
        rel = f"models/{key}.onnx"
        if rel not in checks:
            raise ValueError(f"Missing {rel} in SHA256SUMS")
        actual = hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest()
        if actual != checks[rel]:
            raise ValueError(f"Checksum mismatch for {rel}")
        digests[key] = actual
    return digests


def verify_against_vrp_test(
    report,
    vrp_test_path=ROOT / "benchmarks/vrp-test.json",
    *,
    cutoff=VERIFIED_CUTOFF,
    ap50_tol=1e-4,
):
    """Verify exact 0.05 count parity and AP@50 agreement vs ``benchmarks/vrp-test.json``."""
    ref = json.loads(Path(vrp_test_path).read_text())
    models = report["models"]
    if set(models) != set(VRP_KEYS) or set(ref) != set(VRP_KEYS):
        raise ValueError("Model key mismatch against benchmarks/vrp-test.json")

    ap50_diffs = {}
    for key in VRP_KEYS:
        row = models[key]
        expected = ref[key]
        if row["sha256"] != expected["sha256"]:
            raise ValueError(f"{key}: sha256 mismatch vs vrp-test.json")
        if row["images"] != expected["images"] or row["plates"] != expected["plates"]:
            raise ValueError(f"{key}: image/plate count mismatch vs vrp-test.json")

        matches = [s for s in row["sweep"] if abs(s["threshold"] - cutoff) <= 1e-12]
        if len(matches) != 1:
            raise ValueError(f"{key}: missing cutoff {cutoff} in sweep")
        at_cut = matches[0]
        for field in ("tp", "fp", "fn"):
            if at_cut[field] != expected[field]:
                raise ValueError(
                    f"{key} @ {cutoff}: {field}={at_cut[field]} != vrp-test.json {expected[field]}"
                )
        for field in ("precision", "recall", "f1"):
            if abs(at_cut[field] - expected[field]) > 1e-12:
                raise ValueError(
                    f"{key} @ {cutoff}: {field} mismatch vs vrp-test.json"
                )
        ap_diff = abs(row["ap50_101"] - expected["map50"])
        if ap_diff > ap50_tol:
            raise ValueError(
                f"{key}: ap50_101 diff {ap_diff:.3e} exceeds tolerance {ap50_tol:.3e}"
            )
        ap50_diffs[key] = ap_diff

    return {
        "report": "benchmarks/vrp-test.json",
        "cutoff": cutoff,
        "max_detections": CLI_MAX_DETECTIONS,
        "all_counts_exact_match": True,
        "max_ap50_abs_diff": max(ap50_diffs.values()),
        "ap50_abs_diff_by_model": ap50_diffs,
    }


def evaluate_archive(
    archive_path,
    *,
    cutoffs=DEFAULT_CUTOFFS,
    workers=1,
    verify_path=ROOT / "benchmarks/vrp-test.json",
    root=ROOT,
):
    """Evaluate all eight VRP exports on a single-class COCO test archive."""
    archive_path = Path(archive_path)
    if workers < 1:
        raise ValueError("workers must be >= 1")
    digests = verify_vrp_digests(root=root)
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    cutoffs = tuple(sorted(float(c) for c in cutoffs))

    pair_results = {}
    image_count = None
    plate_count = None
    if workers == 1:
        for size in VRP_SIZES:
            n_img, n_plt, models_part = _evaluate_size_pair(
                archive_path, size, cutoffs, digests
            )
            image_count, plate_count = n_img, n_plt
            pair_results.update(models_part)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(VRP_SIZES))
        ) as pool:
            futures = {
                pool.submit(_evaluate_size_pair, archive_path, size, cutoffs, digests): size
                for size in VRP_SIZES
            }
            for fut in concurrent.futures.as_completed(futures):
                n_img, n_plt, models_part = fut.result()
                image_count, plate_count = n_img, n_plt
                pair_results.update(models_part)

    ordered_models = {key: pair_results[key] for key in VRP_KEYS}
    report = {
        "dataset": {
            "name": "Vehicle Registration Plates (test)",
            "source": "https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data",
            "license": "CC BY 4.0",
            "archive_sha256": archive_sha256,
            "images": image_count,
            "plates": plate_count,
        },
        "protocol": (
            "Single-class VRP test evaluation at IoU >= 0.50 (greedy one-to-one "
            "matching per image in descending score order, NMS IoU <= 0.45, "
            "identical RGB (114, 114, 114) bilinear letterboxing and float32/255 "
            "scaling as detect.py). Precision-recall curves rank up to 100 NMS "
            "detections per image with score > 0.0 globally across the split; "
            "ap50_101 uses COCO 101-point monotone precision interpolation and "
            "ap50_exact integrates the full monotone precision envelope. Fixed "
            "score-cutoff sweeps evaluate pre-specified thresholds (score > "
            "threshold) descriptively with no test-split threshold tuning, "
            "reporting CLI default max_detections = 3 (with exact two-sided 95% "
            "Clopper-Pearson CIs) alongside max_detections = 100 counts."
        ),
        "iou_threshold": IOU_MATCH_THRESHOLD,
        "nms_iou_threshold": NMS_IOU_THRESHOLD,
        "pr_max_detections": PR_MAX_DETECTIONS,
        "cli_max_detections": CLI_MAX_DETECTIONS,
        "cutoffs": list(cutoffs),
        "recall_grid_101": list(RECALL_GRID_101),
        "models": ordered_models,
    }
    if verify_path is not None:
        report["verification"] = verify_against_vrp_test(report, verify_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to VRP test COCO ZIP archive")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to stdout)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes across input sizes (1..4; outputs are identical)",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        default=ROOT / "benchmarks/vrp-test.json",
        help="Reference vrp-test.json for exact 0.05 count verification",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip cross-checking against benchmarks/vrp-test.json",
    )
    args = parser.parse_args()
    verify_path = None if args.no_verify else args.verify
    report = evaluate_archive(
        args.archive, workers=args.workers, verify_path=verify_path
    )
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
