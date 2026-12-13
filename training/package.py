"""Safely stamp ONNX description metadata and log pre/post SHA-256 digests.

Shared ONNX validation, metadata stamping, atomic I/O, SHA256SUMS manifest,
and pair-verification utilities live in this module and are reused by
`training/quantize_vrp.py` for VRP exports.

Only the ONNX `description` metadata entry is rewritten (in-place to preserve
field order and deterministic protobuf bytes); weights, initializers, graph
topology, opset, and all other metadata fields are verified byte-identical.

Run in an isolated Python 3.12 environment with inference dependencies plus onnx==1.23.2:
    # Stamp one rebuilt export and print pre/post SHA-256 provenance JSON
    python training/package.py stamp runs/320/detector-int8.onnx \\
        --output staged/plate-320-int8.onnx --size 320 --precision int8

    # Package all four exports from training/train.py output directories
    python training/package.py package --runs-dir runs \\
        --models-dir staged/models --sha256sums staged/SHA256SUMS \\
        --log staged/packaging-log.json

    # Verify that pre-packaging exports reproduce shipped models/ bit-for-bit
    python training/package.py verify --original-dir /path/to/pre-packaged \\
        --models-dir models --sha256sums SHA256SUMS
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
SIZES = (256, 320)
PRECISIONS = ("fp32", "int8")
EXPECTED_IO_NAMES = ("images", "output0")
SHA256SUMS_ORDER = (
    (256, "fp32"),
    (256, "int8"),
    (320, "fp32"),
    (320, "int8"),
)
LOCAL_PATH_RE = re.compile(r"/(?:tmp|Users|home|content)/|[A-Za-z]:\\Users\\")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path, data):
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


def format_sha256sums(entries):
    """Format sorted `sha256sum`-compatible lines from {rel_path: sha256}."""
    lines = [f"{digest}  {rel_path}" for rel_path, digest in sorted(entries.items())]
    return "\n".join(lines) + "\n"


def load_manifest(path):
    checks = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


def write_sha256sums(
    path,
    entries,
    *,
    expected_count=None,
    allow_overwrite=False,
    label="SHA256SUMS",
    found_keys=None,
):
    """Atomically write a SHA256SUMS manifest with completeness and overwrite guards."""
    if expected_count is not None and len(entries) != expected_count:
        found = sorted(entries) if found_keys is None else sorted(found_keys)
        raise ValueError(
            f"Writing {label} requires all {expected_count} exports, got {found}"
        )
    path = Path(path)
    if not allow_overwrite and path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing {path} without --allow-overwrite"
        )
    atomic_write_bytes(path, format_sha256sums(entries).encode("utf-8"))


def write_or_print_json(payload, log_path):
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if log_path is not None:
        atomic_write_bytes(log_path, rendered.encode("utf-8"))
    sys.stdout.write(rendered)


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


def onnx_graph_sha256(raw):
    """Return the SHA-256 hex digest of a serialized ONNX model's graph bytes."""
    return sha256_bytes(onnx.load_from_string(raw).graph.SerializeToString())


def validate_onnx_contract(
    model,
    size,
    precision,
    *,
    allowed_sizes,
    validate_output_shape=True,
    expected_io_names=EXPECTED_IO_NAMES,
    label="export",
):
    """Validate static I/O contract and QDQ precision invariant on an ONNX model."""
    if size not in allowed_sizes or precision not in PRECISIONS:
        raise ValueError(f"Unknown {label} ({size}, {precision})")
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output, got "
            f"{len(graph.input)} and {len(graph.output)}"
        )
    if expected_io_names is not None:
        exp_in_name, exp_out_name = expected_io_names
        if graph.input[0].name != exp_in_name or graph.output[0].name != exp_out_name:
            raise ValueError(
                f"Expected input {exp_in_name!r} and output {exp_out_name!r}, got "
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


def inspect_onnx_bytes(
    raw,
    size,
    precision,
    *,
    allowed_sizes,
    model_name,
    validate_output_shape=True,
    expected_io_names=EXPECTED_IO_NAMES,
    label="export",
):
    """Validate ONNX bytes without stamping and return an unstamped provenance record."""
    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    validate_onnx_contract(
        model,
        size,
        precision,
        allowed_sizes=allowed_sizes,
        validate_output_shape=validate_output_shape,
        expected_io_names=expected_io_names,
        label=label,
    )
    raw_sha = sha256_bytes(raw)
    graph_sha = sha256_bytes(model.graph.SerializeToString())
    return {
        "model": model_name,
        "size": size,
        "precision": precision,
        "pre_sha256": raw_sha,
        "pre_bytes": len(raw),
        "post_sha256": raw_sha,
        "post_bytes": len(raw),
        "graph_sha256": graph_sha,
        "graph_unchanged": True,
        "description_changed": False,
        "previous_description_sha256": None,
        "stamped_description": None,
    }


def stamp_onnx_bytes(
    raw,
    size,
    precision,
    *,
    description,
    allowed_sizes,
    model_name,
    validate_output_shape=True,
    expected_io_names=EXPECTED_IO_NAMES,
    label="export",
):
    """Return (stamped_bytes, record) without mutating graph weights or topology."""
    if not description or LOCAL_PATH_RE.search(description):
        raise ValueError(
            "Stamped description must be non-empty and free of local paths"
        )

    pre_sha256 = sha256_bytes(raw)
    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    validate_onnx_contract(
        model,
        size,
        precision,
        allowed_sizes=allowed_sizes,
        validate_output_shape=validate_output_shape,
        expected_io_names=expected_io_names,
        label=label,
    )

    before_graph = model.graph.SerializeToString()
    before_graph_sha256 = sha256_bytes(before_graph)
    before_header = _header_snapshot(model)
    before_other_props = _non_description_props(model)

    previous_desc = None
    updated = False
    for prop in model.metadata_props:
        if prop.key == "description":
            if previous_desc is None:
                previous_desc = prop.value
            prop.value = description
            updated = True
    if not updated:
        entry = model.metadata_props.add()
        entry.key = "description"
        entry.value = description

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

    post_sha256 = sha256_bytes(stamped)
    record = {
        "model": model_name,
        "size": size,
        "precision": precision,
        "pre_sha256": pre_sha256,
        "pre_bytes": len(raw),
        "post_sha256": post_sha256,
        "post_bytes": len(stamped),
        "graph_sha256": before_graph_sha256,
        "graph_unchanged": True,
        "description_changed": previous_desc != description,
        "previous_description_sha256": (
            sha256_bytes(previous_desc.encode("utf-8"))
            if previous_desc is not None
            else None
        ),
        "stamped_description": description,
    }
    return stamped, record


def stamp_onnx_file(
    src,
    dst,
    size,
    precision,
    *,
    description,
    allowed_sizes,
    model_name,
    allow_overwrite=False,
    validate_output_shape=True,
    expected_io_names=EXPECTED_IO_NAMES,
    label="export",
):
    """Stamp description metadata on a single ONNX file and write atomically."""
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
    stamped, record = stamp_onnx_bytes(
        raw,
        size,
        precision,
        description=description,
        allowed_sizes=allowed_sizes,
        model_name=model_name,
        validate_output_shape=validate_output_shape,
        expected_io_names=expected_io_names,
        label=label,
    )
    atomic_write_bytes(dst, stamped)
    record["input_name"] = src.name
    record["output_name"] = dst.name
    return record


def verify_onnx_pair(
    original_path,
    packaged_path,
    size,
    precision,
    *,
    description,
    allowed_sizes,
    model_name,
    expected_sha256=None,
    expected_io_names=EXPECTED_IO_NAMES,
    label="export",
):
    """Verify in-memory that stamping original_path reproduces packaged_path exactly."""
    original_path = Path(original_path)
    packaged_path = Path(packaged_path)
    orig_raw = original_path.read_bytes()
    pkg_raw = packaged_path.read_bytes()
    pkg_sha = sha256_bytes(pkg_raw)

    stamped, record = stamp_onnx_bytes(
        orig_raw,
        size,
        precision,
        description=description,
        allowed_sizes=allowed_sizes,
        model_name=model_name,
        expected_io_names=expected_io_names,
        label=label,
    )
    pkg_graph_sha = onnx_graph_sha256(pkg_raw)

    bytes_match = stamped == pkg_raw
    sha_match = record["post_sha256"] == pkg_sha
    graph_match = record["graph_sha256"] == pkg_graph_sha
    manifest_match = expected_sha256 is None or pkg_sha == expected_sha256

    return {
        "model": model_name,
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
        "ok": bytes_match and sha_match and graph_match and manifest_match,
    }


# Backwards-compatible internal aliases
_sha256_bytes = sha256_bytes
_atomic_write_bytes = atomic_write_bytes
_load_manifest = load_manifest
_write_or_print = write_or_print_json


def default_description(size, precision):
    if size not in SIZES or precision not in PRECISIONS:
        raise ValueError(f"Unknown export ({size}, {precision})")
    return (
        f"Thai plate detector | YOLOv8n {size} {precision.upper()} | "
        f"CMU Thailand License Plates v1"
    )


def _validate_contract(model, size, precision, *, validate_output_shape=True):
    validate_onnx_contract(
        model,
        size,
        precision,
        allowed_sizes=SIZES,
        validate_output_shape=validate_output_shape,
        label="export",
    )


def stamp_model_bytes(
    raw,
    size,
    precision,
    *,
    description=None,
    validate_output_shape=True,
):
    """Return (stamped_bytes, record) without mutating any graph weights or topology."""
    target_desc = (
        default_description(size, precision) if description is None else description
    )
    return stamp_onnx_bytes(
        raw,
        size,
        precision,
        description=target_desc,
        allowed_sizes=SIZES,
        model_name=f"{size}-{precision}",
        validate_output_shape=validate_output_shape,
        label="export",
    )


def stamp_file(
    src,
    dst,
    size,
    precision,
    *,
    description=None,
    allow_overwrite=False,
    validate_output_shape=True,
):
    target_desc = (
        default_description(size, precision) if description is None else description
    )
    return stamp_onnx_file(
        src,
        dst,
        size,
        precision,
        description=target_desc,
        allowed_sizes=SIZES,
        model_name=f"{size}-{precision}",
        allow_overwrite=allow_overwrite,
        validate_output_shape=validate_output_shape,
        label="export",
    )


def _resolve_runs_sources(runs_dir):
    runs_dir = Path(runs_dir)
    sources = {}
    for size in SIZES:
        fp32_candidates = (
            runs_dir / str(size) / "fit" / "weights" / "best.onnx",
            runs_dir / str(size) / "detector.onnx",
        )
        int8_candidates = (runs_dir / str(size) / "detector-int8.onnx",)
        for precision, candidates in (
            ("fp32", fp32_candidates),
            ("int8", int8_candidates),
        ):
            for candidate in candidates:
                if candidate.is_file():
                    sources[(size, precision)] = candidate
                    break
    return sources


def package_exports(
    sources,
    models_dir,
    *,
    sha256sums_path=None,
    allow_overwrite=False,
):
    """Stamp all provided {(size, precision): Path} exports into models_dir."""
    if not sources:
        raise ValueError("No source ONNX files provided")
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    records = {}
    sums = {}
    for size, precision in SHA256SUMS_ORDER:
        key = (size, precision)
        if key not in sources:
            continue
        out_name = f"plate-{size}-{precision}.onnx"
        dst = models_dir / out_name
        rec = stamp_file(
            sources[key],
            dst,
            size,
            precision,
            allow_overwrite=allow_overwrite,
        )
        rel_manifest = f"models/{out_name}"
        rec["manifest_path"] = rel_manifest
        records[f"{size}-{precision}"] = rec
        sums[rel_manifest] = rec["post_sha256"]

    if sha256sums_path is not None:
        write_sha256sums(
            sha256sums_path,
            sums,
            expected_count=len(SHA256SUMS_ORDER),
            allow_overwrite=allow_overwrite,
            label="SHA256SUMS",
            found_keys=records,
        )

    return {
        "protocol": (
            "In-place ONNX description metadata stamp only; graph bytes, weights, "
            "opset, IR version, and other metadata_props are verified unchanged."
        ),
        "exports": records,
    }


def verify_pair(
    original_path,
    packaged_path,
    size,
    precision,
    *,
    description=None,
    expected_sha256=None,
    expected_original_sha256=None,
):
    """Verify in-memory that stamping original_path reproduces packaged_path exactly."""
    target_desc = (
        default_description(size, precision) if description is None else description
    )
    result = verify_onnx_pair(
        original_path,
        packaged_path,
        size,
        precision,
        description=target_desc,
        allowed_sizes=SIZES,
        model_name=f"{size}-{precision}",
        expected_sha256=expected_sha256,
        label="export",
    )
    ok = result.pop("ok")
    original_match = (
        None
        if expected_original_sha256 is None
        else result["pre_sha256"] == expected_original_sha256
    )
    result["recorded_original_sha256_match"] = original_match
    result["ok"] = ok and (original_match is not False)
    return result


def _load_recorded_original_hashes(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = {}
    for size_key, entry in data.get("models", {}).items():
        orig = entry.get("original_sha256")
        if orig and size_key.isdigit():
            recorded[(int(size_key), "int8")] = orig
    return recorded


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_stamp = sub.add_parser("stamp", help="Stamp metadata on a single ONNX file.")
    p_stamp.add_argument("input", type=Path)
    p_stamp.add_argument("--output", type=Path, required=True)
    p_stamp.add_argument("--size", type=int, choices=SIZES, required=True)
    p_stamp.add_argument("--precision", choices=PRECISIONS, required=True)
    p_stamp.add_argument("--description", default=None)
    p_stamp.add_argument("--allow-overwrite", action="store_true")
    p_stamp.add_argument("--log", type=Path, default=None)

    p_pkg = sub.add_parser(
        "package", help="Stamp rebuilt ONNX exports into a models directory."
    )
    p_pkg.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory containing {256,320}/fit/weights/best.onnx (or detector.onnx) "
        "and {256,320}/detector-int8.onnx.",
    )
    for size, precision in SHA256SUMS_ORDER:
        p_pkg.add_argument(
            f"--{size}-{precision}",
            dest=f"src_{size}_{precision}",
            type=Path,
            default=None,
            help=f"Explicit source ONNX for {size}-{precision}.",
        )
    p_pkg.add_argument("--models-dir", type=Path, required=True)
    p_pkg.add_argument("--sha256sums", type=Path, default=None)
    p_pkg.add_argument("--allow-overwrite", action="store_true")
    p_pkg.add_argument("--log", type=Path, default=None)

    p_ver = sub.add_parser(
        "verify",
        help="Verify that pre-packaging ONNX files reproduce packaged models bit-for-bit.",
    )
    p_ver.add_argument("--original-dir", type=Path, required=True)
    p_ver.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p_ver.add_argument("--sha256sums", type=Path, default=ROOT / "SHA256SUMS")
    p_ver.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional benchmarks/historical/results.json to verify recorded original_sha256 values.",
    )
    p_ver.add_argument("--log", type=Path, default=None)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stamp":
        record = stamp_file(
            args.input,
            args.output,
            args.size,
            args.precision,
            description=args.description,
            allow_overwrite=args.allow_overwrite,
        )
        write_or_print_json(record, args.log)
        return 0

    if args.command == "package":
        sources = _resolve_runs_sources(args.runs_dir) if args.runs_dir else {}
        for size, precision in SHA256SUMS_ORDER:
            explicit = getattr(args, f"src_{size}_{precision}")
            if explicit is not None:
                sources[(size, precision)] = explicit
        payload = package_exports(
            sources,
            args.models_dir,
            sha256sums_path=args.sha256sums,
            allow_overwrite=args.allow_overwrite,
        )
        write_or_print_json(payload, args.log)
        return 0

    if args.command == "verify":
        sources = _resolve_runs_sources(args.original_dir)
        if not sources:
            raise ValueError(
                f"No pre-packaging ONNX files found in {args.original_dir}"
            )
        manifest = load_manifest(args.sha256sums) if args.sha256sums.is_file() else {}
        recorded = (
            _load_recorded_original_hashes(args.results_json)
            if args.results_json is not None
            else {}
        )
        results = {}
        all_ok = True
        for size, precision in SHA256SUMS_ORDER:
            if (size, precision) not in sources:
                continue
            rel = f"models/plate-{size}-{precision}.onnx"
            res = verify_pair(
                sources[(size, precision)],
                args.models_dir / f"plate-{size}-{precision}.onnx",
                size,
                precision,
                expected_sha256=manifest.get(rel),
                expected_original_sha256=recorded.get((size, precision)),
            )
            results[f"{size}-{precision}"] = res
            all_ok = all_ok and res["ok"]
        payload = {"all_ok": all_ok, "models": results}
        write_or_print_json(payload, args.log)
        return 0 if all_ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
