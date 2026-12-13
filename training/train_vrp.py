"""Prepare VRP v1 splits and fine-tune YOLOv8n FP32 ONNX exports on CUDA.

Reproduces the Vehicle Registration Plates v1 (VRP) dataset preparation,
GPU fine-tuning, and opset-17 FP32 ONNX export across all four shipped input
sizes (256, 320, 480, 640). Static INT8 QDQ quantization and release metadata
stamping live in `training/quantize_vrp.py` and run on CPU.

Prepare the deduplicated YOLO dataset from local COCO archives (CPU only):
    python training/train_vrp.py prepare \\
        --zips-dir /path/to/vrp-archives --work-dir runs/vrp

Or fetch the pinned CC BY 4.0 train/valid COCO archives first:
    python training/train_vrp.py prepare --work-dir runs/vrp --download

Fine-tune all four sizes on CUDA and export raw FP32 ONNX models:
    python training/train_vrp.py train \\
        --work-dir runs/vrp --base /path/to/yolov8n.pt --sizes 256 320 480 640
"""

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VRP_SIZES = (256, 320, 480, 640)
VRP_DATASET_COMMIT = "a51194c739991abb50ac8afe14704aa99a66cf51"
VRP_DATASET_BASE_URL = (
    "https://huggingface.co/datasets/keremberke/"
    f"license-plate-object-detection/resolve/{VRP_DATASET_COMMIT}/data"
)
# Process `valid` before `train` so exact cross-split byte duplicates are
# retained in validation and excluded from training, matching the shipped runs.
VRP_SPLITS = (
    (
        "valid",
        "2ec44d2f6d418a5ad30783bccd2d1883b45aca3baa02843ae5d2421796fe0c01",
        1765,
    ),
    (
        "train",
        "d44bf42f2a46e3df0d88f98311d6bca0eaadbaa0958aa41b629e1c101baddb14",
        6176,
    ),
)
BASE_CHECKPOINT_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
)
BASE_CHECKPOINT_SHA256 = (
    "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
)
DISABLED_TRACKERS = (
    "hub",
    "mlflow",
    "wandb",
    "clearml",
    "comet",
    "dvc",
    "neptune",
    "raytune",
)
TRAIN_KWARGS = {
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
}
EXPORT_KWARGS = {
    "format": "onnx",
    "dynamic": False,
    "simplify": False,
    "opset": 17,
    "batch": 1,
    "half": False,
    "nms": False,
    "device": "cpu",
}


def sha256_file(path):
    """Return the hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path, expected, *, label=None):
    """Verify file SHA-256 and raise ValueError on mismatch."""
    path = Path(path)
    actual = sha256_file(path)
    if actual != expected:
        name = label or path.name
        raise ValueError(
            f"Checksum mismatch for {name}: expected {expected}, got {actual}"
        )
    return actual


def download_verified(url, dest, expected_sha256):
    """Download a pinned file atomically with curl and verify its SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
    )
    os.close(fd)
    try:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "-o", tmp_name, url],
            check=True,
        )
        verify_sha256(tmp_name, expected_sha256, label=dest.name)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def coco_bbox_to_yolo(bbox, width, height):
    """Clip a single-class COCO [x, y, w, h] box to image bounds and convert to YOLO."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: ({width}, {height})")
    x, y, box_w, box_h = bbox
    left = max(0, x)
    top = max(0, y)
    right = min(width, x + box_w)
    bottom = min(height, y + box_h)
    if not (right > left and bottom > top):
        raise ValueError(
            f"Degenerate clipped bbox {bbox!r} for image size ({width}, {height})"
        )
    return (
        f"0 {(right + left) / (2 * width)} {(bottom + top) / (2 * height)} "
        f"{(right - left) / width} {(bottom - top) / height}"
    )


def prepare_vrp(
    work_dir,
    *,
    valid_zip=None,
    train_zip=None,
    zips_dir=None,
    download=False,
    verify_hashes=True,
    expected_counts=None,
    overwrite=False,
):
    """Extract and deduplicate VRP valid/train COCO ZIPs into YOLO layout and vrp.yaml."""
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    vrp_dir = work_dir / "vrp"
    if vrp_dir.exists() and any(vrp_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Refusing to mix into non-empty dataset directory {vrp_dir} "
                "without --overwrite"
            )
        shutil.rmtree(vrp_dir)

    archive_base = Path(zips_dir).resolve() if zips_dir is not None else work_dir
    archive_paths = {
        "valid": Path(valid_zip).resolve()
        if valid_zip is not None
        else archive_base / "valid.zip",
        "train": Path(train_zip).resolve()
        if train_zip is not None
        else archive_base / "train.zip",
    }
    if expected_counts is None and verify_hashes:
        expected_counts = {split: count for split, _, count in VRP_SPLITS}

    seen = set()
    counts = {}
    duplicates_skipped = {}

    for split, expected_sha, _ in VRP_SPLITS:
        archive = archive_paths[split]
        if download and (
            not archive.is_file()
            or (verify_hashes and sha256_file(archive) != expected_sha)
        ):
            download_verified(
                f"{VRP_DATASET_BASE_URL}/{split}.zip",
                archive,
                expected_sha,
            )
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing VRP {split} archive at {archive} "
                "(pass --valid-zip/--train-zip/--zips-dir or --download)"
            )
        if verify_hashes:
            verify_sha256(archive, expected_sha, label=f"{split}.zip")

        dst = vrp_dir / split
        for sub in ("images", "labels"):
            (dst / sub).mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive) as zf:
            payload = json.loads(zf.read("_annotations.coco.json"))
            labels = collections.defaultdict(list)
            for ann in payload["annotations"]:
                if ann["category_id"] != 0:
                    raise ValueError(
                        f"Expected single-class category_id 0 in {split}, "
                        f"got {ann['category_id']!r}"
                    )
                labels[ann["image_id"]].append(ann["bbox"])

            kept = 0
            skipped = 0
            for idx, record in enumerate(payload["images"]):
                raw = zf.read(record["file_name"])
                key = hashlib.sha256(raw).digest()
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)

                width, height = record["width"], record["height"]
                lines = [
                    coco_bbox_to_yolo(bbox, width, height)
                    for bbox in labels[record["id"]]
                ]
                if not lines:
                    raise ValueError(
                        f"Image {record['file_name']!r} in {split} has no plate annotations"
                    )
                # Preserve exact enumerate index filenames (`{idx}.jpg`) so
                # lexicographic glob order matches static INT8 calibration.
                (dst / "images" / f"{idx}.jpg").write_bytes(raw)
                (dst / "labels" / f"{idx}.txt").write_text(
                    "\n".join(lines), encoding="utf-8"
                )
                kept += 1

        if (
            expected_counts is not None
            and split in expected_counts
            and kept != expected_counts[split]
        ):
            raise ValueError(
                f"Unexpected VRP {split} image count: "
                f"expected {expected_counts[split]}, got {kept}"
            )
        counts[split] = kept
        duplicates_skipped[split] = skipped

    yaml_path = work_dir / "vrp.yaml"
    yaml_path.write_text(
        f"path: {vrp_dir}\ntrain: train/images\nval: valid/images\nnames: [plate]\n",
        encoding="utf-8",
    )
    return {
        "vrp_dir": vrp_dir,
        "yaml_path": yaml_path,
        "counts": counts,
        "duplicates_skipped": duplicates_skipped,
    }


def resolve_base_checkpoint(base_path, *, download=False):
    """Ensure the pinned upstream yolov8n.pt checkpoint exists and matches SHA-256."""
    base_path = Path(base_path).resolve()
    if download and (
        not base_path.is_file() or sha256_file(base_path) != BASE_CHECKPOINT_SHA256
    ):
        download_verified(BASE_CHECKPOINT_URL, base_path, BASE_CHECKPOINT_SHA256)
    if not base_path.is_file():
        raise FileNotFoundError(
            f"Missing base checkpoint at {base_path} "
            "(pass --base or add --download)"
        )
    verify_sha256(base_path, BASE_CHECKPOINT_SHA256, label="yolov8n.pt")
    return base_path


def _disable_ultralytics_trackers(settings):
    updates = {key: False for key in DISABLED_TRACKERS if key in settings}
    if updates:
        settings.update(updates)


def train_vrp_size(
    data_yaml,
    base_checkpoint,
    size,
    work_dir,
    output_dir,
    *,
    skip_existing=False,
    allow_overwrite=False,
):
    """Fine-tune one VRP input size on CUDA and export raw opset-17 FP32 ONNX."""
    if size not in VRP_SIZES:
        raise ValueError(f"Unsupported VRP size {size!r}; choose from {VRP_SIZES}")

    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset YAML: {data_yaml}")

    base_checkpoint = resolve_base_checkpoint(base_checkpoint, download=False)
    work_dir = Path(work_dir).resolve()
    output_dir = Path(output_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_out = output_dir / f"vrp-{size}-fp32.onnx"
    pt_out = output_dir / f"vrp-{size}-fp32.pt"
    csv_out = output_dir / f"vrp-{size}.csv"
    if onnx_out.exists():
        if skip_existing:
            return {
                "size": size,
                "skipped": True,
                "onnx": onnx_out.name,
                "sha256": sha256_file(onnx_out),
            }
        if not allow_overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing output {onnx_out} "
                "(pass --skip-existing or --allow-overwrite)"
            )

    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime first: CUDA is not available")

    _disable_ultralytics_trackers(settings)

    model = YOLO(str(base_checkpoint))
    train_args = {
        "data": str(data_yaml),
        "imgsz": size,
        "project": str(work_dir),
        "name": f"fit{size}",
        **TRAIN_KWARGS,
    }
    model.train(**train_args)

    best_pt = Path(model.trainer.best)
    results_csv = best_pt.parent.parent / "results.csv"
    shutil.copy2(best_pt, pt_out)
    shutil.copy2(results_csv, csv_out)

    exported = Path(YOLO(str(best_pt)).export(imgsz=size, **EXPORT_KWARGS))
    shutil.copy2(exported, onnx_out)

    return {
        "size": size,
        "skipped": False,
        "device_name": torch.cuda.get_device_name(),
        "pt": pt_out.name,
        "csv": csv_out.name,
        "onnx": onnx_out.name,
        "sha256": sha256_file(onnx_out),
    }


def train_vrp(
    work_dir,
    base_checkpoint,
    sizes=VRP_SIZES,
    *,
    output_dir=None,
    valid_zip=None,
    train_zip=None,
    zips_dir=None,
    download=False,
    skip_existing=False,
    allow_overwrite=False,
):
    """Prepare VRP if needed, then train and export raw FP32 ONNX for each size."""
    sizes = tuple(sizes)
    for size in sizes:
        if size not in VRP_SIZES:
            raise ValueError(f"Unsupported VRP size {size!r}; choose from {VRP_SIZES}")

    work_dir = Path(work_dir).resolve()
    output_dir = (
        Path(output_dir).resolve() if output_dir is not None else work_dir / "outputs"
    )
    yaml_path = work_dir / "vrp.yaml"
    prep_summary = None
    if not yaml_path.is_file():
        prep_summary = prepare_vrp(
            work_dir,
            valid_zip=valid_zip,
            train_zip=train_zip,
            zips_dir=zips_dir,
            download=download,
        )

    base_path = resolve_base_checkpoint(base_checkpoint, download=download)
    runs = {}
    for size in sizes:
        runs[str(size)] = train_vrp_size(
            yaml_path,
            base_path,
            size,
            work_dir,
            output_dir,
            skip_existing=skip_existing,
            allow_overwrite=allow_overwrite,
        )
    return {
        "dataset_prepared": prep_summary is not None,
        "counts": prep_summary["counts"] if prep_summary is not None else None,
        "sizes": list(sizes),
        "runs": runs,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help="Verify, deduplicate, and convert VRP valid/train COCO ZIPs to YOLO format.",
    )
    p_prep.add_argument(
        "--work-dir",
        type=Path,
        default=Path("runs/vrp"),
        help="Working directory where vrp/ and vrp.yaml are created (default: runs/vrp).",
    )
    p_prep.add_argument("--valid-zip", type=Path, default=None)
    p_prep.add_argument("--train-zip", type=Path, default=None)
    p_prep.add_argument(
        "--zips-dir",
        type=Path,
        default=None,
        help="Directory containing valid.zip and train.zip.",
    )
    p_prep.add_argument(
        "--download",
        action="store_true",
        help="Download missing or mismatched pinned COCO ZIPs from Hugging Face.",
    )
    p_prep.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing vrp/ dataset directory inside --work-dir.",
    )

    p_train = sub.add_parser(
        "train",
        help="Fine-tune VRP YOLOv8n detectors on CUDA and export raw FP32 ONNX files.",
    )
    p_train.add_argument(
        "--work-dir",
        type=Path,
        default=Path("runs/vrp"),
        help="Working directory holding vrp/ and fit<size>/ runs (default: runs/vrp).",
    )
    p_train.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for vrp-<size>-fp32.{onnx,pt} and vrp-<size>.csv "
        "(default: <work-dir>/outputs).",
    )
    p_train.add_argument(
        "--base",
        type=Path,
        default=None,
        help="Path to pretrained yolov8n.pt (default: <work-dir>/yolov8n.pt).",
    )
    p_train.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=VRP_SIZES,
        default=list(VRP_SIZES),
        help="Input sizes to train and export (default: 256 320 480 640).",
    )
    p_train.add_argument("--valid-zip", type=Path, default=None)
    p_train.add_argument("--train-zip", type=Path, default=None)
    p_train.add_argument("--zips-dir", type=Path, default=None)
    p_train.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned COCO ZIPs and yolov8n.pt.",
    )
    p_train.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any size whose output FP32 ONNX already exists.",
    )
    p_train.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Overwrite existing exported FP32 ONNX outputs.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        summary = prepare_vrp(
            args.work_dir,
            valid_zip=args.valid_zip,
            train_zip=args.train_zip,
            zips_dir=args.zips_dir,
            download=args.download,
            overwrite=args.overwrite,
        )
        payload = {
            "counts": summary["counts"],
            "duplicates_skipped": summary["duplicates_skipped"],
            "yaml_name": summary["yaml_path"].name,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    if args.command == "train":
        base = args.base if args.base is not None else args.work_dir / "yolov8n.pt"
        payload = train_vrp(
            args.work_dir,
            base,
            sizes=args.sizes,
            output_dir=args.output_dir,
            valid_zip=args.valid_zip,
            train_zip=args.train_zip,
            zips_dir=args.zips_dir,
            download=args.download,
            skip_existing=args.skip_existing,
            allow_overwrite=args.allow_overwrite,
        )
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
