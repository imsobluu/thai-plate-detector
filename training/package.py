"""Safely stamp ONNX description metadata and log pre/post SHA-256 digests.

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
SHA256SUMS_ORDER = (
    (256, "fp32"),
    (256, "int8"),
    (320, "fp32"),
    (320, "int8"),
)
LOCAL_PATH_RE = re.compile(r"/(?:tmp|Users|home)/|[A-Za-z]:\\Users\\")


def default_description(size, precision):
    if size not in SIZES or precision not in PRECISIONS:
        raise ValueError(f"Unknown export ({size}, {precision})")
    return (
        f"Thai plate detector | YOLOv8n {size} {precision.upper()} | "
        f"CMU Thailand License Plates v1"
    )


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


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
    t = value_info.type.tensor_type
    if not t.HasField("shape"):
        return None
    dims = []
    for d in t.shape.dim:
        if not d.HasField("dim_value") or d.dim_value <= 0:
            return None
        dims.append(int(d.dim_value))
    return tuple(dims)


def _validate_contract(model, size, precision, *, validate_output_shape=True):
    if size not in SIZES or precision not in PRECISIONS:
        raise ValueError(f"Unknown export ({size}, {precision})")
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output, got "
            f"{len(graph.input)} and {len(graph.output)}"
        )
    in_shape = _static_tensor_shape(graph.input[0])
    expected_in = (1, 3, size, size)
    if in_shape != expected_in:
        raise ValueError(f"Expected input shape {expected_in}, got {in_shape}")
    if validate_output_shape:
        out_shape = _static_tensor_shape(graph.output[0])
        expected_out = (1, 5, sum((size // s) ** 2 for s in (8, 16, 32)))
        if out_shape != expected_out:
            raise ValueError(f"Expected output shape {expected_out}, got {out_shape}")

    has_qdq = any(
        n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in graph.node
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
    if not target_desc or LOCAL_PATH_RE.search(target_desc):
        raise ValueError(
            "Stamped description must be non-empty and free of local paths"
        )

    pre_sha256 = _sha256_bytes(raw)
    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    _validate_contract(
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
    after_graph = model.graph.SerializeToString()
    if after_graph != before_graph:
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
        "model": f"{size}-{precision}",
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
    stamped, record = stamp_model_bytes(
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


def format_sha256sums(entries):
    """Format sorted `sha256sum`-compatible lines from {rel_path: sha256}."""
    lines = [f"{digest}  {rel_path}" for rel_path, digest in sorted(entries.items())]
    return "\n".join(lines) + "\n"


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
        if len(sums) != 4:
            raise ValueError(
                f"Writing SHA256SUMS requires all 4 exports, got {sorted(records)}"
            )
        if not allow_overwrite and Path(sha256sums_path).exists():
            raise FileExistsError(
                f"Refusing to overwrite existing {sha256sums_path} without --allow-overwrite"
            )
        _atomic_write_bytes(sha256sums_path, format_sha256sums(sums).encode("utf-8"))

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
    expected_sha256=None,
    expected_original_sha256=None,
):
    """Verify in-memory that stamping original_path reproduces packaged_path exactly."""
    original_path = Path(original_path)
    packaged_path = Path(packaged_path)
    orig_raw = original_path.read_bytes()
    pkg_raw = packaged_path.read_bytes()
    pkg_sha = _sha256_bytes(pkg_raw)

    stamped, record = stamp_model_bytes(orig_raw, size, precision)
    pkg_model = onnx.load_from_string(pkg_raw)
    pkg_graph_sha = _sha256_bytes(pkg_model.graph.SerializeToString())

    bytes_match = stamped == pkg_raw
    sha_match = record["post_sha256"] == pkg_sha
    manifest_match = expected_sha256 is None or pkg_sha == expected_sha256
    original_match = (
        None
        if expected_original_sha256 is None
        else record["pre_sha256"] == expected_original_sha256
    )
    graph_match = record["graph_sha256"] == pkg_graph_sha

    return {
        "model": f"{size}-{precision}",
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
        "recorded_original_sha256_match": original_match,
        "ok": (
            bytes_match
            and sha_match
            and manifest_match
            and graph_match
            and (original_match is not False)
        ),
    }


def _load_manifest(path):
    checks = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


def _load_recorded_original_hashes(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = {}
    for size_key, entry in data.get("models", {}).items():
        orig = entry.get("original_sha256")
        if orig and size_key.isdigit():
            recorded[(int(size_key), "int8")] = orig
    return recorded


def _write_or_print(payload, log_path):
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if log_path is not None:
        _atomic_write_bytes(log_path, rendered.encode("utf-8"))
    sys.stdout.write(rendered)


def main(argv=None):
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
        help="Optional benchmarks/results.json to verify recorded original_sha256 values.",
    )
    p_ver.add_argument("--log", type=Path, default=None)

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
        _write_or_print(record, args.log)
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
        _write_or_print(payload, args.log)
        return 0

    if args.command == "verify":
        sources = _resolve_runs_sources(args.original_dir)
        if not sources:
            raise ValueError(
                f"No pre-packaging ONNX files found in {args.original_dir}"
            )
        manifest = _load_manifest(args.sha256sums) if args.sha256sums.is_file() else {}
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
        _write_or_print(payload, args.log)
        return 0 if all_ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
