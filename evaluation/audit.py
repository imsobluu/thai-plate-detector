"""Dataset geometry and exact/near-duplicate split-leakage audit.

Supports three local ZIP archive formats (kept outside the repository):

- CMU v1 (YOLOv8 multi-split ZIP): ``train/``, ``valid/``, and ``test/`` at
  archive root, each containing ``images/*.jpg`` and matching ``labels/*.txt``
  with single-class (``0``) bounding boxes or polygons.
- AU Parking v4 test (YOLOv8 single-split ZIP): ``test/images/*.jpg`` and
  ``test/labels/*.txt`` at archive root (repacked from the mirror ``test/``
  directory or exported from Roboflow).
- Vehicle Registration Plates test (COCO ZIP): ``_annotations.coco.json`` (at
  archive root or inside a single top-level directory) with one license-plate
  category, ``iscrowd == 0``, positive ``[x, y, w, h]`` boxes, and the
  referenced ``.jpg`` images alongside it.

Reports contain aggregate statistics and digests only; raw filenames, source
IDs, timestamps, and local paths are never emitted.
"""

import argparse
import collections
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from detect import overlap
from evaluation.benchmark import label

COCO_SMALL_MAX = 32 * 32
COCO_MEDIUM_MAX = 96 * 96
AU_MIRROR_REV = "537587b2dbb1b622c5b0da373d4651d64e6b5f4c"
VRP_HF_REV = "a51194c739991abb50ac8afe14704aa99a66cf51"

PROVENANCE = {
    "cmu": {
        "name": "CMU Thailand License Plates v1",
        "source": "https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_format": (
            "YOLOv8 ZIP with train/, valid/, and test/ at archive root; each "
            "split contains images/*.jpg and matching labels/*.txt with "
            "single-class (0) YOLO boxes or polygons."
        ),
    },
    "au": {
        "name": "AU Parking v4 (test)",
        "source": "https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j",
        "mirror": (
            "https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/"
            f"{AU_MIRROR_REV}/test"
        ),
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_format": (
            "YOLOv8 ZIP with test/images/*.jpg and test/labels/*.txt at "
            "archive root (repack the test/ directory from the GitHub mirror "
            "at the pinned revision or export the v4 test split in YOLOv8 "
            "format)."
        ),
    },
    "vrp": {
        "name": "Vehicle Registration Plates (test)",
        "source": (
            "https://huggingface.co/datasets/keremberke/"
            f"license-plate-object-detection/tree/{VRP_HF_REV}/data"
        ),
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_format": (
            "COCO detection ZIP (data/test.zip from Hugging Face) containing "
            "_annotations.coco.json with one license-plate category, "
            "iscrowd == 0, positive [x, y, w, h] boxes, and the referenced "
            ".jpg files in the same archive directory."
        ),
    },
}

_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _dct_matrix(n=32):
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    m = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    m[0] *= np.sqrt(1.0 / n)
    m[1:] *= np.sqrt(2.0 / n)
    return m.astype(np.float32)


_DCT32 = _dct_matrix(32)


@dataclass(frozen=True)
class ImageRecord:
    """In-memory fingerprint and box metadata for one archive image.

    ``sort_key``, ``rf_stem``, and ``ts14`` are used internally for
    deterministic ordering and aggregate grouping and must never be serialized.
    """

    split: str
    sort_key: str
    width: int
    height: int
    mode: str
    is_grayscale: bool
    exif_orientation: int | None
    boxes: tuple[tuple[float, float, float, float], ...]
    rect_boxes: int
    polygon_boxes: int
    raw_sha: str
    rgb_sha: str
    gray_sha: str
    pearson_vec: np.ndarray
    pearson_vec_hflip: np.ndarray
    edge_vec: np.ndarray
    phash: np.uint64
    phash_hflip: np.uint64
    dhash: np.uint64
    dhash_hflip: np.uint64
    rf_stem: str
    ts14: str | None


def coco_size_bucket(area):
    if area < COCO_SMALL_MAX:
        return "small"
    if area < COCO_MEDIUM_MAX:
        return "medium"
    return "large"


def _pearson_vec(gray):
    # Matches the 32x32 grayscale zero-mean unit-norm screen from vrp.py.
    arr = np.asarray(gray.resize((32, 32)), dtype=np.float32).flatten()
    arr -= arr.mean()
    norm = float(np.linalg.norm(arr))
    return arr / max(1.0, norm)


def _edge_vec(gray):
    # Contrast-resilient 32x32 gradient magnitude correlation vector.
    arr = np.asarray(
        gray.resize((34, 34), Image.Resampling.BILINEAR), dtype=np.float32
    )
    gx = arr[1:-1, 2:] - arr[1:-1, :-2]
    gy = arr[2:, 1:-1] - arr[:-2, 1:-1]
    mag = np.hypot(gx, gy).flatten()
    mag -= mag.mean()
    norm = float(np.linalg.norm(mag))
    return mag / max(1.0, norm)


def _phash63(gray):
    arr = np.asarray(
        gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32
    )
    low = (_DCT32 @ arr @ _DCT32.T)[:8, :8].flatten()[1:]
    med = float(np.median(low))
    bits = 0
    for flag in low > med:
        bits = (bits << 1) | int(flag)
    return np.uint64(bits)


def _dhash64(gray):
    arr = np.asarray(
        gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16
    )
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for flag in diff.flatten():
        bits = (bits << 1) | int(flag)
    return np.uint64(bits)


def _extract_stem_and_ts14(member_name):
    base = Path(member_name).name
    stem = base.split(".rf.")[0] if ".rf." in base else Path(base).stem
    ts14 = stem[:14] if len(stem) >= 14 and stem[:14].isdigit() else None
    return stem, ts14


def image_record(
    raw_bytes,
    *,
    split,
    sort_key,
    boxes,
    rect_boxes,
    polygon_boxes,
    member_name,
):
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as im:
        width, height = im.size
        mode = im.mode
        exif = im.getexif()
        orient = exif.get(274) if exif else None
        if orient is not None:
            orient = int(orient)
        rgb = im.convert("RGB")
        rgb_arr = np.asarray(rgb)
        is_gray = bool(
            (rgb_arr[:, :, 0] == rgb_arr[:, :, 1]).all()
            and (rgb_arr[:, :, 1] == rgb_arr[:, :, 2]).all()
        )
        rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        gray = im.convert("L")
        gray_sha = hashlib.sha256(gray.tobytes()).hexdigest()
        gray_flip = gray.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pvec = _pearson_vec(gray)
        pvec_flip = _pearson_vec(gray_flip)
        evec = _edge_vec(gray)
        ph = _phash63(gray)
        ph_flip = _phash63(gray_flip)
        dh = _dhash64(gray)
        dh_flip = _dhash64(gray_flip)
    stem, ts14 = _extract_stem_and_ts14(member_name)
    return ImageRecord(
        split=split,
        sort_key=sort_key,
        width=width,
        height=height,
        mode=mode,
        is_grayscale=is_gray,
        exif_orientation=orient,
        boxes=tuple(tuple(float(v) for v in b) for b in boxes),
        rect_boxes=rect_boxes,
        polygon_boxes=polygon_boxes,
        raw_sha=raw_sha,
        rgb_sha=rgb_sha,
        gray_sha=gray_sha,
        pearson_vec=pvec,
        pearson_vec_hflip=pvec_flip,
        edge_vec=evec,
        phash=ph,
        phash_hflip=ph_flip,
        dhash=dh,
        dhash_hflip=dh_flip,
        rf_stem=stem,
        ts14=ts14,
    )


def find_coco_annotation_member(z):
    candidates = [
        n
        for n in z.namelist()
        if not n.endswith("/") and Path(n).name == "_annotations.coco.json"
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one _annotations.coco.json in archive, found {len(candidates)}"
        )
    return candidates[0]


def load_yolo_split(z, split):
    names = sorted(
        n
        for n in z.namelist()
        if n.startswith(split + "/images/") and n.endswith(".jpg")
    )
    if not names:
        raise ValueError(f"Missing YOLO split '{split}' images in archive")
    records = []
    for name in names:
        raw_bytes = z.read(name)
        label_name = name.replace("/images/", "/labels/")[:-4] + ".txt"
        lines = [
            ln for ln in z.read(label_name).decode().splitlines() if ln.strip()
        ]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
        boxes = []
        rect_count = poly_count = 0
        for ln in lines:
            if len(ln.split()) - 1 == 4:
                rect_count += 1
            else:
                poly_count += 1
            boxes.append(label(ln, w, h))
        records.append(
            image_record(
                raw_bytes,
                split=split,
                sort_key=name,
                boxes=boxes,
                rect_boxes=rect_count,
                polygon_boxes=poly_count,
                member_name=name,
            )
        )
    return records


def load_coco_archive(z, split="test"):
    ann_member = find_coco_annotation_member(z)
    prefix = ann_member[: -len("_annotations.coco.json")]
    coco = json.loads(z.read(ann_member).decode())
    categories = coco.get("categories") or []
    if len(categories) != 1:
        raise ValueError(
            f"Expected single-category COCO archive, found {len(categories)} categories"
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

    records = []
    for img in coco["images"]:
        member = prefix + img["file_name"]
        raw_bytes = z.read(member)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.size != (img["width"], img["height"]):
                raise ValueError(
                    "Image dimensions do not match COCO metadata"
                )
        boxes = truth[img["id"]]
        records.append(
            image_record(
                raw_bytes,
                split=split,
                sort_key=img["file_name"],
                boxes=boxes,
                rect_boxes=len(boxes),
                polygon_boxes=0,
                member_name=img["file_name"],
            )
        )
    if not records:
        raise ValueError("COCO archive contains no images")
    return records


def archive_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(records):
    """Deterministic digest over (split, raw_image_sha256, canonical boxes).

    Independent of ZIP headers, export timestamps, and filenames.
    """
    entries = sorted(
        (
            r.split,
            r.raw_sha,
            json.dumps(
                [[round(v, 4) for v in b] for b in sorted(r.boxes)],
                separators=(",", ":"),
            ),
        )
        for r in records
    )
    digest = hashlib.sha256()
    for split, img_sha, boxes_json in entries:
        digest.update(f"{split}:{img_sha}:{boxes_json}\n".encode())
    return digest.hexdigest()


def split_au_records(records):
    under_half = []
    half_or_more = []
    for r in records:
        widest_rel = max(((b[2] - b[0]) / r.width for b in r.boxes), default=0.0)
        if widest_rel < 0.5:
            under_half.append(r)
        else:
            half_or_more.append(r)
    return under_half, half_or_more


def _quantiles(values):
    if not values:
        return None
    q = np.percentile(values, [0, 10, 50, 90, 100])
    return {
        "min": float(q[0]),
        "p10": float(q[1]),
        "p50": float(q[2]),
        "p90": float(q[3]),
        "max": float(q[4]),
    }


def geometry_summary(records):
    size_counts = {"small": 0, "medium": 0, "large": 0}
    plates_per_image = collections.Counter()
    resolutions = collections.Counter()
    rect_boxes = poly_boxes = empty_images = 0
    gray_images = exif_non_id = 0
    full_frame = near_full_frame = 0
    w_rels = []
    areas = []
    for r in records:
        plates_per_image[len(r.boxes)] += 1
        resolutions[(r.width, r.height)] += 1
        rect_boxes += r.rect_boxes
        poly_boxes += r.polygon_boxes
        if not r.boxes:
            empty_images += 1
        if r.is_grayscale:
            gray_images += 1
        if r.exif_orientation is not None and r.exif_orientation != 1:
            exif_non_id += 1
        for x1, y1, x2, y2 in r.boxes:
            bw = x2 - x1
            bh = y2 - y1
            area = bw * bh
            size_counts[coco_size_bucket(area)] += 1
            areas.append(area)
            w_rel = bw / r.width
            h_rel = bh / r.height
            w_rels.append(w_rel)
            if w_rel >= 1.0 - 1e-6 and h_rel >= 1.0 - 1e-6:
                full_frame += 1
            if w_rel >= 0.95 and h_rel >= 0.95:
                near_full_frame += 1
    top_res = [
        {"width": w, "height": h, "images": c}
        for (w, h), c in resolutions.most_common(5)
    ]
    return {
        "images": len(records),
        "plates": sum(size_counts.values()),
        "empty_images": empty_images,
        "rect_boxes": rect_boxes,
        "polygon_boxes": poly_boxes,
        "plates_per_image": {
            str(k): plates_per_image[k] for k in sorted(plates_per_image)
        },
        "grayscale_images": gray_images,
        "exif_non_identity_orientation_images": exif_non_id,
        "unique_resolutions": len(resolutions),
        "top_resolutions": top_res,
        "full_frame_boxes": full_frame,
        "near_full_frame_boxes": near_full_frame,
        "coco_size_counts": size_counts,
        "relative_width_quantiles": _quantiles(w_rels),
        "area_px2_quantiles": _quantiles(areas),
    }


def _hamming_matrix(hashes_a, hashes_b, chunk=128):
    a = np.asarray(hashes_a, dtype=np.uint64)
    b = np.asarray(hashes_b, dtype=np.uint64)
    out = np.empty((len(a), len(b)), dtype=np.uint8)
    for start in range(0, len(a), chunk):
        end = min(len(a), start + chunk)
        xor = (a[start:end, None] ^ b[None, :]).view(np.uint8).reshape(
            end - start, len(b), 8
        )
        out[start:end] = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)
    return out


def _cluster_stats(sim_matrix, threshold):
    adj = collections.defaultdict(list)
    rows, cols = np.where(np.triu(sim_matrix >= threshold, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        adj[i].append(j)
        adj[j].append(i)
    seen = set()
    sizes = []
    for node in adj:
        if node in seen:
            continue
        queue = [node]
        seen.add(node)
        count = 0
        while queue:
            cur = queue.pop()
            count += 1
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        sizes.append(count)
    return {
        "pairs": len(rows),
        "clusters": len(sizes),
        "cluster_images": sum(sizes),
        "excess_images": sum(s - 1 for s in sizes),
    }


def intra_audit(records):
    n = len(records)
    raw_dups = n - len({r.raw_sha for r in records})
    rgb_dups = n - len({r.rgb_sha for r in records})
    gray_dups = n - len({r.gray_sha for r in records})
    stem_dups = n - len({r.rf_stem for r in records})
    if n < 2:
        return {
            "images": n,
            "exact_file_duplicates": raw_dups,
            "exact_rgb_duplicates": rgb_dups,
            "exact_grayscale_duplicates": gray_dups,
            "duplicate_source_stems": stem_dups,
            "max_pearson": None,
            "max_hflip_pearson": None,
            "pearson_pairs_ge_95": 0,
            "pearson_pairs_ge_98": 0,
            "pearson_hflip_pairs_ge_95": 0,
            "pearson_ge_95_clusters": 0,
            "pearson_ge_95_cluster_images": 0,
            "pearson_ge_95_excess_images": 0,
            "pearson_ge_95_earlier_matches_sorted": 0,
            "phash_pairs_le_0": 0,
            "phash_pairs_le_4": 0,
            "phash_pairs_le_6": 0,
            "phash_hflip_pairs_le_4": 0,
            "dhash_pairs_le_0": 0,
            "dhash_pairs_le_4": 0,
        }

    ordered = sorted(records, key=lambda r: r.sort_key)
    vecs = np.stack([r.pearson_vec for r in ordered])
    vecs_f = np.stack([r.pearson_vec_hflip for r in ordered])
    sim = vecs @ vecs.T
    sim_f = vecs @ vecs_f.T
    tri = np.triu_indices(n, k=1)
    sim_tri = sim[tri]
    sim_f_tri = sim_f[tri]
    clusters = _cluster_stats(sim, 0.95)
    earlier_sorted = sum(
        1 for i in range(1, n) if float(sim[i, :i].max()) >= 0.95
    )

    ph = np.array([r.phash for r in ordered], dtype=np.uint64)
    ph_f = np.array([r.phash_hflip for r in ordered], dtype=np.uint64)
    dh = np.array([r.dhash for r in ordered], dtype=np.uint64)
    ph_d = _hamming_matrix(ph, ph)[tri]
    ph_fd = _hamming_matrix(ph, ph_f)[tri]
    dh_d = _hamming_matrix(dh, dh)[tri]

    return {
        "images": n,
        "exact_file_duplicates": raw_dups,
        "exact_rgb_duplicates": rgb_dups,
        "exact_grayscale_duplicates": gray_dups,
        "duplicate_source_stems": stem_dups,
        "max_pearson": float(sim_tri.max()),
        "max_hflip_pearson": float(sim_f_tri.max()),
        "pearson_pairs_ge_95": clusters["pairs"],
        "pearson_pairs_ge_98": int((sim_tri >= 0.98).sum()),
        "pearson_hflip_pairs_ge_95": int((sim_f_tri >= 0.95).sum()),
        "pearson_ge_95_clusters": clusters["clusters"],
        "pearson_ge_95_cluster_images": clusters["cluster_images"],
        "pearson_ge_95_excess_images": clusters["excess_images"],
        "pearson_ge_95_earlier_matches_sorted": earlier_sorted,
        "phash_pairs_le_0": int((ph_d == 0).sum()),
        "phash_pairs_le_4": int((ph_d <= 4).sum()),
        "phash_pairs_le_6": int((ph_d <= 6).sum()),
        "phash_hflip_pairs_le_4": int((ph_fd <= 4).sum()),
        "dhash_pairs_le_0": int((dh_d == 0).sum()),
        "dhash_pairs_le_4": int((dh_d <= 4).sum()),
    }


def cross_audit(records_a, records_b):
    if not records_a or not records_b:
        return {
            "images_a": len(records_a),
            "images_b": len(records_b),
            "exact_file_matches": 0,
            "exact_rgb_matches": 0,
            "exact_grayscale_matches": 0,
            "shared_source_stems": 0,
            "shared_stem_exact_box_matches": 0,
            "shared_ts14_timestamps": 0,
            "images_a_with_shared_ts14": 0,
            "images_b_with_shared_ts14": 0,
            "max_pearson": None,
            "max_hflip_pearson": None,
            "max_edge_corr": None,
            "pearson_pairs_ge_95": 0,
            "pearson_pairs_ge_90": 0,
            "pearson_hflip_pairs_ge_95": 0,
            "edge_pairs_ge_75": 0,
            "phash_pairs_le_0": 0,
            "phash_pairs_le_4": 0,
            "phash_pairs_le_6": 0,
            "phash_hflip_pairs_le_4": 0,
            "dhash_pairs_le_0": 0,
            "dhash_pairs_le_4": 0,
        }

    raw_b = {r.raw_sha for r in records_b}
    rgb_b = {r.rgb_sha for r in records_b}
    gray_b = {r.gray_sha for r in records_b}
    stem_b_map = collections.defaultdict(list)
    for r in records_b:
        stem_b_map[r.rf_stem].append(r)

    shared_stems = 0
    shared_stem_exact_box = 0
    for ra in records_a:
        matches_b = stem_b_map.get(ra.rf_stem)
        if not matches_b:
            continue
        shared_stems += 1
        if any(
            max(
                (overlap(ba, bb) for ba in ra.boxes for bb in rb.boxes),
                default=0.0,
            )
            >= 0.999
            for rb in matches_b
        ):
            shared_stem_exact_box += 1

    ts_a = {r.ts14 for r in records_a if r.ts14 is not None}
    ts_b = {r.ts14 for r in records_b if r.ts14 is not None}
    shared_ts = ts_a & ts_b

    va = np.stack([r.pearson_vec for r in records_a])
    vb = np.stack([r.pearson_vec for r in records_b])
    vbf = np.stack([r.pearson_vec_hflip for r in records_b])
    ea = np.stack([r.edge_vec for r in records_a])
    eb = np.stack([r.edge_vec for r in records_b])
    sim = va @ vb.T
    sim_f = va @ vbf.T
    esim = ea @ eb.T

    ph_a = np.array([r.phash for r in records_a], dtype=np.uint64)
    ph_b = np.array([r.phash for r in records_b], dtype=np.uint64)
    ph_bf = np.array([r.phash_hflip for r in records_b], dtype=np.uint64)
    dh_a = np.array([r.dhash for r in records_a], dtype=np.uint64)
    dh_b = np.array([r.dhash for r in records_b], dtype=np.uint64)

    ph_d = _hamming_matrix(ph_a, ph_b)
    ph_fd = _hamming_matrix(ph_a, ph_bf)
    dh_d = _hamming_matrix(dh_a, dh_b)

    return {
        "images_a": len(records_a),
        "images_b": len(records_b),
        "exact_file_matches": sum(1 for r in records_a if r.raw_sha in raw_b),
        "exact_rgb_matches": sum(1 for r in records_a if r.rgb_sha in rgb_b),
        "exact_grayscale_matches": sum(
            1 for r in records_a if r.gray_sha in gray_b
        ),
        "shared_source_stems": shared_stems,
        "shared_stem_exact_box_matches": shared_stem_exact_box,
        "shared_ts14_timestamps": len(shared_ts),
        "images_a_with_shared_ts14": sum(
            1 for r in records_a if r.ts14 in shared_ts
        ),
        "images_b_with_shared_ts14": sum(
            1 for r in records_b if r.ts14 in shared_ts
        ),
        "max_pearson": float(sim.max()),
        "max_hflip_pearson": float(sim_f.max()),
        "max_edge_corr": float(esim.max()),
        "pearson_pairs_ge_95": int((sim >= 0.95).sum()),
        "pearson_pairs_ge_90": int((sim >= 0.90).sum()),
        "pearson_hflip_pairs_ge_95": int((sim_f >= 0.95).sum()),
        "edge_pairs_ge_75": int((esim >= 0.75).sum()),
        "phash_pairs_le_0": int((ph_d == 0).sum()),
        "phash_pairs_le_4": int((ph_d <= 4).sum()),
        "phash_pairs_le_6": int((ph_d <= 6).sum()),
        "phash_hflip_pairs_le_4": int((ph_fd <= 4).sum()),
        "dhash_pairs_le_0": int((dh_d == 0).sum()),
        "dhash_pairs_le_4": int((dh_d <= 4).sum()),
    }


def timestamp_prefix_audit(cmu_splits):
    """Aggregate audit of 14-digit YYYYMMDDHHMMSS source filename prefixes.

    Emits counts and similarity quantiles only; never emits timestamp strings
    or filenames.
    """
    all_records = [
        r for sp in ("train", "valid", "test") for r in cmu_splits[sp]
    ]
    by_ts = collections.defaultdict(list)
    for r in all_records:
        if r.ts14 is not None:
            by_ts[r.ts14].append(r)

    groups_by_combo = collections.Counter()
    same_ts_pearsons = []
    same_ts_phashes = []
    multi_groups = cross_groups = 0
    for grp in by_ts.values():
        if len(grp) < 2:
            continue
        multi_groups += 1
        splits = sorted({r.split for r in grp})
        if len(splits) > 1:
            cross_groups += 1
        groups_by_combo["+".join(splits)] += 1
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                same_ts_pearsons.append(
                    float(grp[i].pearson_vec @ grp[j].pearson_vec)
                )
                same_ts_phashes.append(
                    int(int(grp[i].phash ^ grp[j].phash).bit_count())
                )

    train_ts = {r.ts14 for r in cmu_splits["train"] if r.ts14 is not None}
    valid_ts = {r.ts14 for r in cmu_splits["valid"] if r.ts14 is not None}
    valid_with_train = sum(
        1 for r in cmu_splits["valid"] if r.ts14 in train_ts
    )
    test_with_train = sum(1 for r in cmu_splits["test"] if r.ts14 in train_ts)
    test_with_valid = sum(1 for r in cmu_splits["test"] if r.ts14 in valid_ts)

    return {
        "images_with_ts14_prefix": sum(
            1 for r in all_records if r.ts14 is not None
        ),
        "total_images": len(all_records),
        "multi_image_groups": multi_groups,
        "cross_split_groups": cross_groups,
        "groups_by_split_combination": dict(sorted(groups_by_combo.items())),
        "valid_images_sharing_ts14_with_train": valid_with_train,
        "test_images_sharing_ts14_with_train": test_with_train,
        "test_images_sharing_ts14_with_valid": test_with_valid,
        "same_ts14_pair_pearson_quantiles": _quantiles(same_ts_pearsons),
        "same_ts14_pair_phash_quantiles": _quantiles(same_ts_phashes),
        "note": (
            "Shared 14-digit YYYYMMDDHHMMSS source filename prefixes across "
            "splits have low direct pixel similarity and may represent either "
            "multiple camera viewpoints from the same listing/vehicle or "
            "batch-timestamped uploads. Visual duplicate screening alone "
            "cannot rule out group-level split overlap."
        ),
    }


def audit_archives(*, cmu_path=None, au_path=None, vrp_path=None):
    if cmu_path is None and au_path is None and vrp_path is None:
        raise ValueError("Provide at least one archive (--cmu, --au, or --vrp)")

    provenance = {}
    datasets = {}
    leakage = {}

    cmu_splits = None
    cmu_all = None
    if cmu_path is not None:
        with zipfile.ZipFile(cmu_path) as z:
            cmu_splits = {
                sp: load_yolo_split(z, sp) for sp in ("train", "valid", "test")
            }
        cmu_all = [
            r for sp in ("train", "valid", "test") for r in cmu_splits[sp]
        ]
        provenance["cmu"] = {
            **PROVENANCE["cmu"],
            "archive_sha256": archive_sha256(cmu_path),
            "content_sha256": content_sha256(cmu_all),
            "note": (
                "Outer Roboflow ZIP digests vary across exports due to export "
                "timestamps in metadata headers; content_sha256 binds the "
                "split assignments, raw image bytes, and parsed boxes."
            ),
        }
        datasets["cmu"] = {
            "all": geometry_summary(cmu_all),
            "train": geometry_summary(cmu_splits["train"]),
            "valid": geometry_summary(cmu_splits["valid"]),
            "test": geometry_summary(cmu_splits["test"]),
        }
        leakage["cmu_intra_split"] = {
            "all": intra_audit(cmu_all),
            "train": intra_audit(cmu_splits["train"]),
            "valid": intra_audit(cmu_splits["valid"]),
            "test": intra_audit(cmu_splits["test"]),
        }
        leakage["cmu_inter_split"] = {
            "train_vs_valid": cross_audit(
                cmu_splits["train"], cmu_splits["valid"]
            ),
            "train_vs_test": cross_audit(
                cmu_splits["train"], cmu_splits["test"]
            ),
            "valid_vs_test": cross_audit(
                cmu_splits["valid"], cmu_splits["test"]
            ),
        }
        leakage["cmu_filename_timestamp_groups"] = timestamp_prefix_audit(
            cmu_splits
        )

    au_records = None
    if au_path is not None:
        with zipfile.ZipFile(au_path) as z:
            au_records = load_yolo_split(z, "test")
        au_under, au_half = split_au_records(au_records)
        provenance["au"] = {
            **PROVENANCE["au"],
            "archive_sha256": archive_sha256(au_path),
            "content_sha256": content_sha256(au_records),
        }
        datasets["au"] = {
            "all": geometry_summary(au_records),
            "under_half": geometry_summary(au_under),
            "half_or_more": geometry_summary(au_half),
        }
        leakage.setdefault("external_intra_split", {})["au"] = intra_audit(
            au_records
        )

    vrp_records = None
    if vrp_path is not None:
        with zipfile.ZipFile(vrp_path) as z:
            vrp_records = load_coco_archive(z, split="test")
        provenance["vrp"] = {
            **PROVENANCE["vrp"],
            "archive_sha256": archive_sha256(vrp_path),
            "content_sha256": content_sha256(vrp_records),
        }
        datasets["vrp"] = {"all": geometry_summary(vrp_records)}
        leakage.setdefault("external_intra_split", {})["vrp"] = intra_audit(
            vrp_records
        )

    if cmu_splits is not None and (au_records is not None or vrp_records is not None):
        cmu_vs_ext = {}
        if au_records is not None:
            cmu_vs_ext["cmu_all_vs_au"] = cross_audit(cmu_all, au_records)
            for sp in ("train", "valid", "test"):
                cmu_vs_ext[f"cmu_{sp}_vs_au"] = cross_audit(
                    cmu_splits[sp], au_records
                )
        if vrp_records is not None:
            cmu_vs_ext["cmu_all_vs_vrp"] = cross_audit(cmu_all, vrp_records)
            for sp in ("train", "valid", "test"):
                cmu_vs_ext[f"cmu_{sp}_vs_vrp"] = cross_audit(
                    cmu_splits[sp], vrp_records
                )
        leakage["cmu_vs_external"] = cmu_vs_ext

    if au_records is not None and vrp_records is not None:
        leakage["external_vs_external"] = {
            "au_vs_vrp": cross_audit(au_records, vrp_records)
        }

    limitations = [
        (
            "Pixel-similarity and perceptual-hash screens detect exact copies "
            "and closely framed near-duplicates, not different camera angles "
            "of the same vehicle, dealer lot, or shared upstream source."
        ),
        (
            "Contrast and color preprocessing (such as grayscale adaptive "
            "histogram equalization in AU Parking v4) reduces 32x32 grayscale "
            "Pearson correlation below 0.95 even on identical source scenes; "
            "cross-dataset audits therefore combine pixel Pearson, gradient-edge "
            "correlation, DCT pHash, Roboflow source stems, and box IoU."
        ),
        (
            "On heavily cropped, grayscale, histogram-equalized plate frames "
            "(such as AU Parking v4 full-frame crops), 64-bit dHash produces "
            "unrelated horizontal-gradient collisions; 32x32 Pearson correlation "
            "and 63-bit DCT pHash are the more reliable visual screens."
        ),
        (
            "Empty-scene false-positive behavior is not tested when empty_images "
            "is zero."
        ),
    ]
    if "cmu" in datasets and datasets["cmu"]["all"]["coco_size_counts"]["small"] == 0:
        limitations.append(
            "CMU v1 contains zero COCO-small plates (< 32^2 px^2) across all "
            "splits, so small-plate recall cannot be assessed from CMU alone."
        )

    return {
        "protocol": (
            "Dataset geometry and split-leakage audit. Exact screens compare "
            "SHA-256 of raw encoded file bytes, decoded RGB pixel bytes, "
            "decoded 8-bit grayscale pixel bytes, Roboflow source stems "
            "(prefix before '.rf.'), and box IoU (>= 0.999) for stem matches. "
            "Near-duplicate screens compute 32x32 grayscale zero-mean "
            "unit-norm Pearson correlation (normal and horizontally flipped), "
            "contrast-resilient 32x32 gradient-magnitude (edge) correlation, "
            "63-bit 32x32 DCT perceptual hash (pHash Hamming <= 0, <= 4, <= 6), "
            "and 64-bit 9x8 difference hash (dHash <= 0, <= 4). COCO box size "
            "buckets use pixel area: small < 32^2 (1024), medium [32^2, 96^2) "
            "([1024, 9216)), large >= 96^2 (9216). No filenames, private IDs, "
            "timestamps, or local paths are written."
        ),
        "reproduce": (
            "python -m evaluation audit --cmu /path/to/cmu-v1.zip "
            "--au /path/to/au-test.zip --vrp /path/to/vrp-test.zip"
        ),
        "provenance": provenance,
        "datasets": datasets,
        "leakage_audit": leakage,
        "limitations": limitations,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--cmu", type=Path, help="Path to local CMU v1 YOLOv8 ZIP")
    parser.add_argument(
        "--au", type=Path, help="Path to local AU Parking v4 test YOLOv8 ZIP"
    )
    parser.add_argument(
        "--vrp", type=Path, help="Path to local VRP test COCO ZIP"
    )
    parser.add_argument(
        "--output", type=Path, help="Optional output JSON path (defaults to stdout)"
    )
    args = parser.parse_args(argv)
    report = audit_archives(cmu_path=args.cmu, au_path=args.au, vrp_path=args.vrp)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
