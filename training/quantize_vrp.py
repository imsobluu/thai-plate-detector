"""Quantize VRP FP32 ONNX exports to static INT8 QDQ and stamp release metadata.

Reproduces all eight shipped VRP ONNX models across the four input sizes
(256, 320, 480, 640 x FP32, INT8) from raw FP32 exports and the prepared VRP
training split (`vrp/train/images`). Calibration samples 160 training images
deterministically (`random.Random(17)`) with centered RGB (114, 114, 114)
bilinear letterboxing, matching `detect.py`.

Only the ONNX `description` metadata property is rewritten during stamping;
weights, initializers, serialized graph bytes, opset, IR version, and all other
metadata properties are verified unchanged.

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
        --verify-vrp-packaging benchmarks/vrp-packaging.json

    # Stamp a single raw VRP export with identical-graph verification
    python training/quantize_vrp.py stamp raw-480-fp32.onnx \\
        --output runs/vrp-staged/vrp-480-fp32.onnx --size 480 --precision fp32

    # Verify raw pre-packaging VRP exports reproduce shipped models/ bit-for-bit
    python training/quantize_vrp.py verify \\
        --raw-dir /path/to/raw-vrp-exports \\
        --models-dir models --sha256sums SHA256SUMS \\
        --vrp-packaging benchmarks/vrp-packaging.json
"""

import argparse
import hashlib
import json
import os
import random
import re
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
VRP_SIZES = (256, 320, 480, 640)
PRECISIONS = ("fp32", "int8")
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
LOCAL_PATH_RE = re.compile(r"/(?:tmp|Users|home|content)/|[A-Za-z]:\\Users\\")


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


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


def _header_snapshot(model):
    return (
        int(model.ir_version),
        [(o.domain, int(o.version)) for o in model.opset_import],
        model.producer_name,
        model.producer_version,
        model.domain,
        int(model.model_version),
        model.doc_string,
    )


def _non_description_props(model):
    return [(p.key, p.value) for p in model.metadata_props if p.key != "description"]


def _static_tensor_shape(value_info):
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    dims = []
    for dim in tensor_type.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _validate_vrp_contract(model, size, precision, *, validate_output_shape=True):
    if size not in VRP_SIZES or precision not in PRECISIONS:
        raise ValueError(f"Unknown VRP export ({size}, {precision})")
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output, got "
            f"{len(graph.input)} and {len(graph.output)}"
        )
    if graph.input[0].name != "images" or graph.output[0].name != "output0":
        raise ValueError(
            f"Expected input 'images' and output 'output0', got "
            f"{graph.input[0].name!r} and {graph.output[0].name!r}"
        )
    in_shape = _static_tensor_shape(graph.input[0])
    expected_in = (1, 3, size, size)
    if in_shape != expected_in:
        raise ValueError(f"Expected input shape {expected_in}, got {in_shape}")
    if validate_output_shape:
        out_shape = _static_tensor_shape(graph.output[0])
        expected_out = (1, 5, sum((size // stride) ** 2 for stride in (8, 16, 32)))
        if out_shape != expected_out:
            raise ValueError(f"Expected output shape {expected_out}, got {out_shape}")

    has_qdq = any(
        node.op_type in ("QuantizeLinear", "DequantizeLinear") for node in graph.node
    )
    if precision == "int8" and not has_qdq:
        raise ValueError("Expected QDQ nodes for precision='int8', found none")
    if precision == "fp32" and has_qdq:
        raise ValueError("Found QDQ nodes in model marked precision='fp32'")


def _check_metadata_paths(model):
    for prop in model.metadata_props:
        if LOCAL_PATH_RE.search(prop.value):
            raise ValueError(
                f"Local filesystem path detected in ONNX metadata_props[{prop.key!r}]"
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
    if not target_desc or LOCAL_PATH_RE.search(target_desc):
        raise ValueError(
            "Stamped description must be non-empty and free of local paths"
        )

    pre_sha256 = _sha256_bytes(raw)
    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    _validate_vrp_contract(
        model, size, precision, validate_output_shape=validate_output_shape
    )

    before_graph = model.graph.SerializeToString()
    before_graph_sha256 = _sha256_bytes(before_graph)
    before_header = _header_snapshot(model)
    before_other_props = _non_description_props(model)

    previous_desc = None
    updated = False
    for prop in model.metadata_props:
        if prop.key == "description":
            if previous_desc is None:
                previous_desc = prop.value
            prop.value = target_desc
            updated = True
    if not updated:
        entry = model.metadata_props.add()
        entry.key = "description"
        entry.value = target_desc

    _check_metadata_paths(model)
    if model.graph.SerializeToString() != before_graph:
        raise RuntimeError("Refusing output: ONNX graph bytes changed during stamping")
    if _header_snapshot(model) != before_header:
        raise RuntimeError("Refusing output: ONNX model header changed during stamping")
    if _non_description_props(model) != before_other_props:
        raise RuntimeError(
            "Refusing output: non-description metadata_props changed during stamping"
        )

    stamped = model.SerializeToString()
    reloaded = onnx.load_from_string(stamped)
    onnx.checker.check_model(reloaded, full_check=True)
    if reloaded.graph.SerializeToString() != before_graph:
        raise RuntimeError("Refusing output: round-trip graph bytes diverged")

    post_sha256 = _sha256_bytes(stamped)
    record = {
        "model": f"vrp-{size}-{precision}",
        "size": size,
        "precision": precision,
        "pre_sha256": pre_sha256,
        "pre_bytes": len(raw),
        "post_sha256": post_sha256,
        "post_bytes": len(stamped),
        "graph_sha256": before_graph_sha256,
        "graph_unchanged": True,
        "description_changed": previous_desc != target_desc,
        "previous_description_sha256": (
            _sha256_bytes(previous_desc.encode("utf-8"))
            if previous_desc is not None
            else None
        ),
        "stamped_description": target_desc,
    }
    return stamped, record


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
    src = Path(src)
    dst = Path(dst)
    if not allow_overwrite and dst.exists() and dst.resolve() == src.resolve():
        raise ValueError(
            "Refusing to overwrite input file in place without --allow-overwrite"
        )
    if not allow_overwrite and dst.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output {dst} without --allow-overwrite"
        )
    raw = src.read_bytes()
    stamped, record = stamp_vrp_bytes(
        raw,
        size,
        precision,
        description=description,
        validate_output_shape=validate_output_shape,
    )
    _atomic_write_bytes(dst, stamped)
    record["input_name"] = src.name
    record["output_name"] = dst.name
    return record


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
        int8_model = onnx.load_from_string(raw_int8_bytes)
        _validate_vrp_contract(
            int8_model, size, "int8", validate_output_shape=validate_output_shape
        )
        graph_sha = _sha256_bytes(int8_model.graph.SerializeToString())
        raw_sha = _sha256_bytes(raw_int8_bytes)
        final_bytes = raw_int8_bytes
        record = {
            "model": f"vrp-{size}-int8",
            "size": size,
            "precision": "int8",
            "pre_sha256": raw_sha,
            "pre_bytes": len(raw_int8_bytes),
            "post_sha256": raw_sha,
            "post_bytes": len(raw_int8_bytes),
            "graph_sha256": graph_sha,
            "graph_unchanged": True,
            "description_changed": False,
            "previous_description_sha256": None,
            "stamped_description": None,
        }

    _atomic_write_bytes(output_int8_path, final_bytes)
    record["fp32_input_name"] = fp32_path.name
    record["fp32_input_sha256"] = _sha256_bytes(fp32_raw)
    record["output_name"] = output_int8_path.name
    record["calibration_seed"] = seed
    record["calibration_samples"] = sample_count
    record["excluded_nodes"] = [DFL_NODE_NAME]
    return record


def format_sha256sums(entries):
    """Format sorted `sha256sum`-compatible lines from {rel_path: sha256}."""
    lines = [f"{digest}  {rel_path}" for rel_path, digest in sorted(entries.items())]
    return "\n".join(lines) + "\n"


def _load_manifest(path):
    checks = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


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
    original_path = Path(original_path)
    packaged_path = Path(packaged_path)
    orig_raw = original_path.read_bytes()
    pkg_raw = packaged_path.read_bytes()
    pkg_sha = _sha256_bytes(pkg_raw)

    stamped, record = stamp_vrp_bytes(
        orig_raw, size, precision, description=description
    )
    pkg_model = onnx.load_from_string(pkg_raw)
    pkg_graph_sha = _sha256_bytes(pkg_model.graph.SerializeToString())

    bytes_match = stamped == pkg_raw
    sha_match = record["post_sha256"] == pkg_sha
    graph_match = record["graph_sha256"] == pkg_graph_sha
    manifest_match = expected_sha256 is None or pkg_sha == expected_sha256
    expected_graph_match = (
        None
        if expected_graph_sha256 is None
        else record["graph_sha256"] == expected_graph_sha256
    )
    source_match = (
        None
        if expected_source_sha256 is None
        else record["pre_sha256"] == expected_source_sha256
    )

    return {
        "model": f"vrp-{size}-{precision}",
        "original_name": original_path.name,
        "packaged_name": packaged_path.name,
        "pre_sha256": record["pre_sha256"],
        "pre_bytes": record["pre_bytes"],
        "packaged_sha256": pkg_sha,
        "packaged_bytes": len(pkg_raw),
        "re_stamped_sha256": record["post_sha256"],
        "graph_sha256": record["graph_sha256"],
        "graph_identical": graph_match,
        "exact_byte_match": bytes_match,
        "post_sha256_match": sha_match,
        "manifest_sha256_match": manifest_match,
        "vrp_packaging_graph_sha256_match": expected_graph_match,
        "vrp_packaging_source_sha256_match": source_match,
        "ok": (
            bytes_match
            and sha_match
            and graph_match
            and manifest_match
            and (expected_graph_match is not False)
            and (source_match is not False)
        ),
    }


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
    produced_sha = _sha256_bytes(produced_raw)
    produced_model = onnx.load_from_string(produced_raw)
    produced_graph_sha = _sha256_bytes(produced_model.graph.SerializeToString())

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
        ref_model = onnx.load_from_string(ref_raw)
        ref_graph_sha = _sha256_bytes(ref_model.graph.SerializeToString())
        result["reference_sha256"] = _sha256_bytes(ref_raw)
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
        _load_manifest(verify_sha256sums_path)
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
            model = onnx.load_from_string(raw)
            onnx.checker.check_model(model, full_check=True)
            _validate_vrp_contract(
                model, size, "fp32", validate_output_shape=validate_output_shape
            )
            _atomic_write_bytes(fp32_out, raw)
            raw_sha = _sha256_bytes(raw)
            fp32_rec = {
                "model": f"vrp-{size}-fp32",
                "size": size,
                "precision": "fp32",
                "pre_sha256": raw_sha,
                "pre_bytes": len(raw),
                "post_sha256": raw_sha,
                "post_bytes": len(raw),
                "graph_sha256": _sha256_bytes(model.graph.SerializeToString()),
                "graph_unchanged": True,
                "description_changed": False,
                "previous_description_sha256": None,
                "stamped_description": None,
                "input_name": fp32_src.name,
                "output_name": fp32_out.name,
            }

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
        if len(sums) != len(VRP_EXPORTS):
            raise ValueError(
                f"Writing VRP SHA256SUMS requires all {len(VRP_EXPORTS)} exports, "
                f"got {sorted(exports)}"
            )
        if not allow_overwrite and Path(sha256sums_path).exists():
            raise FileExistsError(
                f"Refusing to overwrite existing {sha256sums_path} "
                "without --allow-overwrite"
            )
        _atomic_write_bytes(sha256sums_path, format_sha256sums(sums).encode("utf-8"))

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


def _write_or_print(payload, log_path):
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if log_path is not None:
        _atomic_write_bytes(log_path, rendered.encode("utf-8"))
    sys.stdout.write(rendered)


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
        help="Optional benchmarks/vrp-packaging.json to verify sha256, graph_sha256, and source_sha256.",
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
        _write_or_print(record, args.log)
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
        _write_or_print(payload, args.log)
        if "verification" in payload and not payload["verification"]["all_ok"]:
            return 1
        return 0

    if args.command == "verify":
        if not args.raw_dir:
            parser.error("Provide at least one --raw-dir")
        sources = _resolve_raw_vrp_sources(raw_dirs=args.raw_dir)
        if not sources:
            raise ValueError("No raw pre-packaging VRP ONNX files found")
        manifest = _load_manifest(args.sha256sums) if args.sha256sums.is_file() else {}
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
        _write_or_print(payload, args.log)
        return 0 if all_ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
