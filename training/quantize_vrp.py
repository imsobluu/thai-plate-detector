"""Quantize VRP FP32 ONNX exports to static INT8 QDQ and stamp release metadata.

Reproduces all eight shipped VRP ONNX models across the four input sizes
(256, 320, 480, 640 x FP32, INT8) from raw FP32 exports and the prepared VRP
training split (`vrp/train/images`). Calibration samples 160 training images
deterministically (`random.Random(17)`) with centered RGB (114, 114, 114)
bilinear letterboxing, matching `detect.py`.

Only the ONNX `description` metadata property is rewritten during stamping;
weights, initializers, serialized graph bytes, opset, IR version, and all other
metadata properties are verified unchanged via the shared helpers in
`training/package.py`.

Run in an isolated Python 3.12 environment with inference dependencies plus
onnx==1.23.2:
    # Reproduce all eight VRP models into a staging directory and verify against models/
    python training/quantize_vrp.py quantize \\
        --vrp-dir /path/to/vrp \\
        --fp32-dir /path/to/raw-fp32-exports \\
        --output-dir runs/vrp-staged/models \\
        --sha256sums runs/vrp-staged/SHA256SUMS \\
        --verify-models-dir models \\
        --verify-sha256sums SHA256SUMS \\
        --verify-vrp-packaging benchmarks/results/vrp-packaging.json

    # Stamp a single raw VRP export with identical-graph verification
    python training/quantize_vrp.py stamp raw-480-fp32.onnx \\
        --output runs/vrp-staged/vrp-480-fp32.onnx --size 480 --precision fp32

    # Verify raw pre-packaging VRP exports reproduce shipped models/ bit-for-bit
    python training/quantize_vrp.py verify \\
        --raw-dir /path/to/raw-vrp-exports \\
        --models-dir models --sha256sums SHA256SUMS \\
        --vrp-packaging benchmarks/results/vrp-packaging.json
"""

import argparse
import json
import random
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.package import (
    LOCAL_PATH_RE,
    PRECISIONS,
    atomic_write_bytes,
    format_sha256sums,
    inspect_onnx_bytes,
    load_manifest,
    onnx_graph_sha256,
    sha256_bytes,
    stamp_onnx_bytes,
    stamp_onnx_file,
    validate_onnx_contract,
    verify_onnx_pair,
    write_or_print_json,
    write_sha256sums,
)

VRP_SIZES = (256, 320, 480, 640)
VRP_EXPORTS = (
    (256, "fp32"),
    (256, "int8"),
    (320, "fp32"),
    (320, "int8"),
    (480, "fp32"),
    (480, "int8"),
    (640, "fp32"),
    (640, "int8"),
)
CALIBRATION_SEED = 17
CALIBRATION_SAMPLES = 160
DFL_NODE_NAME = "/model.22/dfl/conv/Conv"
VRP_DESCRIPTION = (
    "YOLOv8n license plate detector trained on Vehicle Registration Plates v1"
)

# Backwards-compatible internal aliases
_sha256_bytes = sha256_bytes
_atomic_write_bytes = atomic_write_bytes
_load_manifest = load_manifest
_write_or_print = write_or_print_json

__all__ = [
    "CALIBRATION_SAMPLES",
    "CALIBRATION_SEED",
    "DFL_NODE_NAME",
    "LOCAL_PATH_RE",
    "PRECISIONS",
    "ROOT",
    "VRP_DESCRIPTION",
    "VRP_EXPORTS",
    "VRP_SIZES",
    "VrpCalibrationReader",
    "build_parser",
    "format_sha256sums",
    "letterbox_array",
    "main",
    "quantize_vrp_model",
    "reproduce_vrp_exports",
    "resolve_calibration_images_dir",
    "stamp_vrp_bytes",
    "stamp_vrp_file",
    "verify_vrp_pair",
]


def resolve_calibration_images_dir(path):
    """Resolve a VRP root or images directory to the training JPEG folder."""
    path = Path(path)
    for candidate in (
        path / "train" / "images",
        path / "vrp" / "train" / "images",
        path,
    ):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    raise FileNotFoundError(
        f"No VRP training JPEGs found under {path} "
        "(expected <vrp>/train/images/*.jpg or a directory of *.jpg files)"
    )


def letterbox_array(image, size):
    """Resize preserving aspect ratio onto a centered RGB (114, 114, 114) square."""
    width, height = image.size
    ratio = size / max(width, height)
    resized_w = max(1, round(width * ratio))
    resized_h = max(1, round(height * ratio))
    resized = image.convert("RGB").resize(
        (resized_w, resized_h), Image.Resampling.BILINEAR
    )
    frame = Image.new("RGB", (size, size), (114, 114, 114))
    frame.paste(resized, ((size - resized_w) // 2, (size - resized_h) // 2))
    return np.ascontiguousarray(
        np.asarray(frame).transpose(2, 0, 1)[None], dtype=np.float32
    ) * np.float32(1 / 255)


class VrpCalibrationReader(CalibrationDataReader):
    """Deterministic letterboxed training-image reader for VRP static INT8 QDQ."""

    def __init__(
        self,
        vrp_dir,
        size,
        *,
        seed=CALIBRATION_SEED,
        sample_count=CALIBRATION_SAMPLES,
    ):
        if size not in VRP_SIZES:
            raise ValueError(f"Unsupported VRP size {size!r}; choose from {VRP_SIZES}")
        if sample_count <= 0:
            raise ValueError(f"Expected positive sample_count, got {sample_count!r}")
        images_dir = resolve_calibration_images_dir(vrp_dir)
        candidates = sorted(images_dir.glob("*.jpg"))
        if len(candidates) < sample_count:
            raise ValueError(
                f"Need at least {sample_count} calibration JPEGs in {images_dir}, "
                f"found {len(candidates)}"
            )
        selected = random.Random(seed).sample(candidates, sample_count)
        self.size = size
        self.seed = seed
        self.sample_count = sample_count
        self.selected_names = [path.name for path in selected]
        self._files = iter(selected)

    def get_next(self):
        path = next(self._files, None)
        if path is None:
            return None
        with Image.open(path) as im:
            return {"images": letterbox_array(im, self.size)}


def _validate_vrp_contract(model, size, precision, *, validate_output_shape=True):
    validate_onnx_contract(
        model,
        size,
        precision,
        allowed_sizes=VRP_SIZES,
        validate_output_shape=validate_output_shape,
        label="VRP export",
    )


def stamp_vrp_bytes(
    raw,
    size,
    precision,
    *,
    description=None,
    validate_output_shape=True,
):
    """Return (stamped_bytes, record) without mutating graph weights or topology."""
    target_desc = VRP_DESCRIPTION if description is None else description
    return stamp_onnx_bytes(
        raw,
        size,
        precision,
        description=target_desc,
        allowed_sizes=VRP_SIZES,
        model_name=f"vrp-{size}-{precision}",
        validate_output_shape=validate_output_shape,
        label="VRP export",
    )


def stamp_vrp_file(
    src,
    dst,
    size,
    precision,
    *,
    description=None,
    allow_overwrite=False,
    validate_output_shape=True,
):
    """Stamp description metadata on a single VRP ONNX file and write atomically."""
    target_desc = VRP_DESCRIPTION if description is None else description
    return stamp_onnx_file(
        src,
        dst,
        size,
        precision,
        description=target_desc,
        allowed_sizes=VRP_SIZES,
        model_name=f"vrp-{size}-{precision}",
        allow_overwrite=allow_overwrite,
        validate_output_shape=validate_output_shape,
        label="VRP export",
    )


def quantize_vrp_model(
    fp32_path,
    output_int8_path,
    vrp_dir,
    size,
    *,
    stamp=True,
    description=None,
    seed=CALIBRATION_SEED,
    sample_count=CALIBRATION_SAMPLES,
    allow_overwrite=False,
    validate_output_shape=True,
):
    """Quantize one VRP FP32 ONNX export to static QDQ INT8 and optionally stamp it."""
    if size not in VRP_SIZES:
        raise ValueError(f"Unsupported VRP size {size!r}; choose from {VRP_SIZES}")

    fp32_path = Path(fp32_path)
    output_int8_path = Path(output_int8_path)
    if not allow_overwrite and output_int8_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output {output_int8_path} "
            "without --allow-overwrite"
        )

    fp32_raw = fp32_path.read_bytes()
    fp32_model = onnx.load_from_string(fp32_raw)
    onnx.checker.check_model(fp32_model, full_check=True)
    _validate_vrp_contract(
        fp32_model, size, "fp32", validate_output_shape=validate_output_shape
    )

    with tempfile.TemporaryDirectory(prefix=f"vrp-quant-{size}-") as tmp:
        tmp_dir = Path(tmp)
        prep_path = tmp_dir / f"pre-{size}.onnx"
        raw_int8_path = tmp_dir / f"raw-{size}-int8.onnx"

        quant_pre_process(
            str(fp32_path),
            str(prep_path),
            skip_optimization=True,
            skip_symbolic_shape=True,
        )
        reader = VrpCalibrationReader(
            vrp_dir,
            size,
            seed=seed,
            sample_count=sample_count,
        )
        quantize_static(
            str(prep_path),
            str(raw_int8_path),
            reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=[DFL_NODE_NAME],
            extra_options={"WeightSymmetric": True},
        )
        onnx.checker.check_model(str(raw_int8_path), full_check=True)
        raw_int8_bytes = raw_int8_path.read_bytes()

    if stamp:
        final_bytes, record = stamp_vrp_bytes(
            raw_int8_bytes,
            size,
            "int8",
            description=description,
            validate_output_shape=validate_output_shape,
        )
    else:
        final_bytes = raw_int8_bytes
        record = inspect_onnx_bytes(
            raw_int8_bytes,
            size,
            "int8",
            allowed_sizes=VRP_SIZES,
            model_name=f"vrp-{size}-int8",
            validate_output_shape=validate_output_shape,
            label="VRP export",
        )

    atomic_write_bytes(output_int8_path, final_bytes)
    record["fp32_input_name"] = fp32_path.name
    record["fp32_input_sha256"] = sha256_bytes(fp32_raw)
    record["output_name"] = output_int8_path.name
    record["calibration_seed"] = seed
    record["calibration_samples"] = sample_count
    record["excluded_nodes"] = [DFL_NODE_NAME]
    return record


def _load_vrp_packaging(path):
    return json.loads(Path(path).read_text(encoding="utf-8")).get("models", {})


def verify_vrp_pair(
    original_path,
    packaged_path,
    size,
    precision,
    *,
    description=None,
    expected_sha256=None,
    expected_graph_sha256=None,
    expected_source_sha256=None,
):
    """Verify in-memory that stamping original_path reproduces packaged_path exactly."""
    target_desc = VRP_DESCRIPTION if description is None else description
    result = verify_onnx_pair(
        original_path,
        packaged_path,
        size,
        precision,
        description=target_desc,
        allowed_sizes=VRP_SIZES,
        model_name=f"vrp-{size}-{precision}",
        expected_sha256=expected_sha256,
        label="VRP export",
    )
    ok = result.pop("ok")
    expected_graph_match = (
        None
        if expected_graph_sha256 is None
        else result["graph_sha256"] == expected_graph_sha256
    )
    source_match = (
        None
        if expected_source_sha256 is None
        else result["pre_sha256"] == expected_source_sha256
    )
    result["vrp_packaging_graph_sha256_match"] = expected_graph_match
    result["vrp_packaging_source_sha256_match"] = source_match
    result["ok"] = (
        ok and (expected_graph_match is not False) and (source_match is not False)
    )
    return result


def _check_reproduced_output(
    output_path,
    record,
    size,
    precision,
    *,
    verify_models_dir=None,
    manifest=None,
    vrp_packaging=None,
):
    key = f"vrp-{size}-{precision}"
    rel = f"models/{key}.onnx"
    produced_raw = Path(output_path).read_bytes()
    produced_sha = sha256_bytes(produced_raw)
    produced_graph_sha = onnx_graph_sha256(produced_raw)

    result = {
        "model": key,
        "produced_sha256": produced_sha,
        "pre_sha256": record["pre_sha256"],
        "graph_sha256": produced_graph_sha,
        "graph_unchanged": record["graph_unchanged"]
        and produced_graph_sha == record["graph_sha256"],
        "exact_byte_match": None,
        "graph_identical": None,
        "manifest_sha256_match": None,
        "vrp_packaging_sha256_match": None,
        "vrp_packaging_graph_sha256_match": None,
        "vrp_packaging_source_sha256_match": None,
    }

    checks = [result["graph_unchanged"]]
    if verify_models_dir is not None:
        ref_path = Path(verify_models_dir) / f"{key}.onnx"
        ref_raw = ref_path.read_bytes()
        ref_graph_sha = onnx_graph_sha256(ref_raw)
        result["reference_sha256"] = sha256_bytes(ref_raw)
        result["exact_byte_match"] = produced_raw == ref_raw
        result["graph_identical"] = produced_graph_sha == ref_graph_sha
        checks.extend([result["exact_byte_match"], result["graph_identical"]])

    if manifest:
        expected = manifest.get(rel)
        if expected is not None:
            result["manifest_sha256_match"] = produced_sha == expected
            checks.append(result["manifest_sha256_match"])

    if vrp_packaging and key in vrp_packaging:
        hashes = vrp_packaging[key]
        result["vrp_packaging_sha256_match"] = produced_sha == hashes.get("sha256")
        result["vrp_packaging_graph_sha256_match"] = produced_graph_sha == hashes.get(
            "graph_sha256"
        )
        result["vrp_packaging_source_sha256_match"] = record[
            "pre_sha256"
        ] == hashes.get("source_sha256")
        checks.extend(
            [
                result["vrp_packaging_sha256_match"],
                result["vrp_packaging_graph_sha256_match"],
                result["vrp_packaging_source_sha256_match"],
            ]
        )

    result["ok"] = all(checks)
    return result


def reproduce_vrp_exports(
    fp32_sources,
    vrp_dir,
    output_dir,
    *,
    stamp=True,
    description=None,
    seed=CALIBRATION_SEED,
    sample_count=CALIBRATION_SAMPLES,
    sha256sums_path=None,
    verify_models_dir=None,
    verify_sha256sums_path=None,
    verify_vrp_packaging_path=None,
    allow_overwrite=False,
    validate_output_shape=True,
):
    """Reproduce VRP FP32 + INT8 ONNX exports for all provided sizes into output_dir."""
    if not fp32_sources:
        raise ValueError("No raw VRP FP32 ONNX sources provided")
    for size in fp32_sources:
        if size not in VRP_SIZES:
            raise ValueError(f"Unsupported VRP size {size!r}; choose from {VRP_SIZES}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = (
        load_manifest(verify_sha256sums_path)
        if verify_sha256sums_path is not None
        else None
    )
    vrp_packaging = (
        _load_vrp_packaging(verify_vrp_packaging_path)
        if verify_vrp_packaging_path is not None
        else None
    )
    do_verify = any(
        x is not None
        for x in (verify_models_dir, verify_sha256sums_path, verify_vrp_packaging_path)
    )

    exports = {}
    sums = {}
    verification_models = {}
    all_ok = True

    for size in VRP_SIZES:
        if size not in fp32_sources:
            continue
        fp32_src = Path(fp32_sources[size])
        fp32_out = output_dir / f"vrp-{size}-fp32.onnx"
        int8_out = output_dir / f"vrp-{size}-int8.onnx"

        if stamp:
            fp32_rec = stamp_vrp_file(
                fp32_src,
                fp32_out,
                size,
                "fp32",
                description=description,
                allow_overwrite=allow_overwrite,
                validate_output_shape=validate_output_shape,
            )
        else:
            if not allow_overwrite and fp32_out.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing output {fp32_out} "
                    "without --allow-overwrite"
                )
            raw = fp32_src.read_bytes()
            fp32_rec = inspect_onnx_bytes(
                raw,
                size,
                "fp32",
                allowed_sizes=VRP_SIZES,
                model_name=f"vrp-{size}-fp32",
                validate_output_shape=validate_output_shape,
                label="VRP export",
            )
            atomic_write_bytes(fp32_out, raw)
            fp32_rec["input_name"] = fp32_src.name
            fp32_rec["output_name"] = fp32_out.name

        int8_rec = quantize_vrp_model(
            fp32_src,
            int8_out,
            vrp_dir,
            size,
            stamp=stamp,
            description=description,
            seed=seed,
            sample_count=sample_count,
            allow_overwrite=allow_overwrite,
            validate_output_shape=validate_output_shape,
        )

        for precision, out_path, rec in (
            ("fp32", fp32_out, fp32_rec),
            ("int8", int8_out, int8_rec),
        ):
            key = f"vrp-{size}-{precision}"
            rel = f"models/{key}.onnx"
            rec["manifest_path"] = rel
            exports[key] = rec
            sums[rel] = rec["post_sha256"]
            if do_verify:
                ver = _check_reproduced_output(
                    out_path,
                    rec,
                    size,
                    precision,
                    verify_models_dir=verify_models_dir,
                    manifest=manifest,
                    vrp_packaging=vrp_packaging,
                )
                verification_models[key] = ver
                all_ok = all_ok and ver["ok"]

    if sha256sums_path is not None:
        write_sha256sums(
            sha256sums_path,
            sums,
            expected_count=len(VRP_EXPORTS),
            allow_overwrite=allow_overwrite,
            label="VRP SHA256SUMS",
            found_keys=exports,
        )

    payload = {
        "protocol": (
            "Static MinMax QDQ INT8 calibration on 160 deterministic letterboxed "
            "VRP training images (seed 17, per-channel symmetric Conv weights, "
            "/model.22/dfl/conv/Conv excluded in FP32) with in-place ONNX "
            "description metadata stamping and identical-graph verification."
        ),
        "calibration": {
            "seed": seed,
            "samples": sample_count,
            "excluded_nodes": [DFL_NODE_NAME],
        },
        "stamped": stamp,
        "exports": exports,
    }
    if do_verify:
        payload["verification"] = {
            "all_ok": all_ok,
            "models": verification_models,
        }
    return payload


def _resolve_fp32_sources(
    *,
    fp32_dirs=(),
    archives=(),
    explicit=None,
    sizes=VRP_SIZES,
    extract_dir=None,
):
    sources = {}
    explicit = explicit or {}
    for size in sizes:
        if explicit.get(size) is not None:
            sources[size] = Path(explicit[size])

    for raw_dir in fp32_dirs:
        base = Path(raw_dir)
        for size in sizes:
            if size in sources:
                continue
            candidates = (
                base / f"vrp-{size}-fp32.onnx",
                base / f"{size}.onnx",
                base / "outputs" / f"vrp-{size}-fp32.onnx",
                base / "outputs" / f"{size}.onnx",
                base / f"fit{size}" / "weights" / "best.onnx",
            )
            for candidate in candidates:
                if candidate.is_file():
                    sources[size] = candidate
                    break

    if archives:
        if extract_dir is None:
            raise ValueError("extract_dir is required when reading ZIP archives")
        extract_dir = Path(extract_dir)
        for archive_path in archives:
            with zipfile.ZipFile(archive_path) as zf:
                if zf.testzip() is not None:
                    raise ValueError(f"Corrupt ZIP archive: {archive_path}")
                names = set(zf.namelist())
                for size in sizes:
                    if size in sources:
                        continue
                    for member in (f"vrp-{size}-fp32.onnx", f"{size}.onnx"):
                        if member in names:
                            dest = extract_dir / f"vrp-{size}-fp32.onnx"
                            dest.write_bytes(zf.read(member))
                            sources[size] = dest
                            break

    return sources


def _resolve_raw_vrp_sources(raw_dirs=(), explicit=None):
    sources = {}
    explicit = explicit or {}
    for key, path in explicit.items():
        if path is not None:
            sources[key] = Path(path)
    for raw_dir in raw_dirs:
        base = Path(raw_dir)
        for size, precision in VRP_EXPORTS:
            if (size, precision) in sources:
                continue
            candidates = [base / f"vrp-{size}-{precision}.onnx"]
            if precision == "fp32":
                candidates.extend(
                    [
                        base / f"{size}.onnx",
                        base / "outputs" / f"vrp-{size}-fp32.onnx",
                        base / "outputs" / f"{size}.onnx",
                    ]
                )
            for candidate in candidates:
                if candidate.is_file():
                    sources[(size, precision)] = candidate
                    break
    return sources


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_quant = sub.add_parser(
        "quantize",
        help="Quantize raw VRP FP32 ONNX files to INT8 and stamp all outputs.",
    )
    p_quant.add_argument(
        "--vrp-dir",
        type=Path,
        required=True,
        help="Prepared VRP dataset directory (containing train/images/*.jpg).",
    )
    p_quant.add_argument(
        "--fp32-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing raw VRP FP32 exports (repeatable).",
    )
    p_quant.add_argument(
        "--archive",
        type=Path,
        action="append",
        default=[],
        help="ZIP archive containing exported {size}.onnx files (repeatable).",
    )
    for size in VRP_SIZES:
        p_quant.add_argument(
            f"--fp32-{size}",
            dest=f"fp32_{size}",
            type=Path,
            default=None,
            help=f"Explicit raw FP32 ONNX path for size {size}.",
        )
    p_quant.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=VRP_SIZES,
        default=list(VRP_SIZES),
        help="Input sizes to process (default: 256 320 480 640).",
    )
    p_quant.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Staging directory for vrp-<size>-{fp32,int8}.onnx outputs.",
    )
    p_quant.add_argument("--sha256sums", type=Path, default=None)
    p_quant.add_argument("--description", default=None)
    p_quant.add_argument(
        "--no-stamp",
        action="store_true",
        help="Emit raw unstamped ONNX exports without rewriting description metadata.",
    )
    p_quant.add_argument(
        "--seed",
        type=int,
        default=CALIBRATION_SEED,
        help=f"Calibration sampling seed (default: {CALIBRATION_SEED}).",
    )
    p_quant.add_argument(
        "--samples",
        type=int,
        default=CALIBRATION_SAMPLES,
        help=f"Calibration image count (default: {CALIBRATION_SAMPLES}).",
    )
    p_quant.add_argument(
        "--verify-models-dir",
        type=Path,
        default=None,
        help="Optional shipped models/ directory for byte and graph comparison.",
    )
    p_quant.add_argument(
        "--verify-sha256sums",
        type=Path,
        default=None,
        help="Optional SHA256SUMS file to verify reproduced output digests.",
    )
    p_quant.add_argument(
        "--verify-vrp-packaging",
        type=Path,
        default=None,
        help="Optional benchmarks/results/vrp-packaging.json to verify sha256, graph_sha256, and source_sha256.",
    )
    p_quant.add_argument("--allow-overwrite", action="store_true")
    p_quant.add_argument("--log", type=Path, default=None)

    p_stamp = sub.add_parser(
        "stamp", help="Stamp release description metadata on a single VRP ONNX file."
    )
    p_stamp.add_argument("input", type=Path)
    p_stamp.add_argument("--output", type=Path, required=True)
    p_stamp.add_argument("--size", type=int, choices=VRP_SIZES, required=True)
    p_stamp.add_argument("--precision", choices=PRECISIONS, required=True)
    p_stamp.add_argument("--description", default=None)
    p_stamp.add_argument("--allow-overwrite", action="store_true")
    p_stamp.add_argument("--log", type=Path, default=None)

    p_ver = sub.add_parser(
        "verify",
        help="Verify that stamping raw VRP ONNX files reproduces shipped models bit-for-bit.",
    )
    p_ver.add_argument(
        "--raw-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing raw pre-packaging vrp-*.onnx files (repeatable).",
    )
    p_ver.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p_ver.add_argument("--sha256sums", type=Path, default=ROOT / "SHA256SUMS")
    p_ver.add_argument("--vrp-packaging", type=Path, default=None)
    p_ver.add_argument("--description", default=None)
    p_ver.add_argument("--log", type=Path, default=None)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stamp":
        record = stamp_vrp_file(
            args.input,
            args.output,
            args.size,
            args.precision,
            description=args.description,
            allow_overwrite=args.allow_overwrite,
        )
        write_or_print_json(record, args.log)
        return 0

    if args.command == "quantize":
        explicit = {size: getattr(args, f"fp32_{size}") for size in VRP_SIZES}
        with tempfile.TemporaryDirectory(prefix="vrp-archives-") as extract_dir:
            sources = _resolve_fp32_sources(
                fp32_dirs=args.fp32_dir,
                archives=args.archive,
                explicit=explicit,
                sizes=args.sizes,
                extract_dir=extract_dir,
            )
            missing = [size for size in args.sizes if size not in sources]
            if missing:
                raise FileNotFoundError(
                    f"Missing raw VRP FP32 ONNX sources for sizes {missing}"
                )
            payload = reproduce_vrp_exports(
                sources,
                args.vrp_dir,
                args.output_dir,
                stamp=not args.no_stamp,
                description=args.description,
                seed=args.seed,
                sample_count=args.samples,
                sha256sums_path=args.sha256sums,
                verify_models_dir=args.verify_models_dir,
                verify_sha256sums_path=args.verify_sha256sums,
                verify_vrp_packaging_path=args.verify_vrp_packaging,
                allow_overwrite=args.allow_overwrite,
            )
        write_or_print_json(payload, args.log)
        if "verification" in payload and not payload["verification"]["all_ok"]:
            return 1
        return 0

    if args.command == "verify":
        if not args.raw_dir:
            parser.error("Provide at least one --raw-dir")
        sources = _resolve_raw_vrp_sources(raw_dirs=args.raw_dir)
        if not sources:
            raise ValueError("No raw pre-packaging VRP ONNX files found")
        manifest = load_manifest(args.sha256sums) if args.sha256sums.is_file() else {}
        vrp_packaging = (
            _load_vrp_packaging(args.vrp_packaging)
            if args.vrp_packaging is not None
            else {}
        )
        results = {}
        all_ok = True
        for size, precision in VRP_EXPORTS:
            if (size, precision) not in sources:
                continue
            key = f"vrp-{size}-{precision}"
            rel = f"models/{key}.onnx"
            hashes = vrp_packaging.get(key, {})
            res = verify_vrp_pair(
                sources[(size, precision)],
                args.models_dir / f"{key}.onnx",
                size,
                precision,
                description=args.description,
                expected_sha256=manifest.get(rel),
                expected_graph_sha256=hashes.get("graph_sha256"),
                expected_source_sha256=hashes.get("source_sha256"),
            )
            results[key] = res
            all_ok = all_ok and res["ok"]
        payload = {"all_ok": all_ok, "models": results}
        write_or_print_json(payload, args.log)
        return 0 if all_ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
