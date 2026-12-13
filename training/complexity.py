"""Compute exact fused parameter counts and Conv-only MACs/FLOPs for ONNX exports.

Run in an isolated Python 3.12 environment with inference dependencies plus onnx==1.23.2:
    python training/complexity.py --output benchmarks/results/complexity.json
    python training/complexity.py --check benchmarks/results/complexity.json
    python training/complexity.py --family vrp --output benchmarks/results/vrp-complexity.json
    python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json
    python training/complexity.py --model path/to/model.onnx
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import AttributeProto, numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ((320, "int8"), (320, "fp32"), (256, "int8"), (256, "fp32"))
VRP_EXPORTS = (
    (256, "int8"),
    (256, "fp32"),
    (320, "int8"),
    (320, "fp32"),
    (480, "int8"),
    (480, "fp32"),
    (640, "int8"),
    (640, "fp32"),
)
FAMILIES = {
    "cmu": {"prefix": "plate", "exports": EXPORTS, "key_prefix": ""},
    "vrp": {"prefix": "vrp", "exports": VRP_EXPORTS, "key_prefix": "vrp-"},
}
DFL_NODE_NAME = "/model.22/dfl/conv/Conv"
GIGA = 1_000_000_000
OTHER_MAC_OPS = frozenset(
    {
        "BatchNormalization",
        "ConvInteger",
        "ConvTranspose",
        "Gemm",
        "MatMul",
        "MatMulInteger",
        "QLinearConv",
    }
)
PROTOCOL = (
    "Exact static analysis of exported ONNX graphs via onnx.shape_inference "
    "(strict_mode=True, data_prop=True) verified against the ONNX Conv output-shape "
    "formula. Parameter counts report fused learned Conv weights and biases "
    "(Ultralytics fuses BatchNormalization into Conv at export; 0 BatchNormalization "
    "nodes remain) and exclude the fixed 16-element DFL projection constant "
    "(/model.22/dfl/conv/Conv, values 0..15), QDQ quantization scales/zero-points, "
    "and graph Constant nodes. Compute counts use the Conv-only convention at batch 1 "
    "with 1 MAC = 2 FLOPs (1 multiply + 1 add), excluding Conv bias additions and all "
    "non-Conv ops (uncounted ops are inventoried per model). For INT8 QDQ exports, "
    "MACs/FLOPs denote nominal arithmetic operations across the 63 quantized Conv "
    "nodes (integer MACs in ORT) plus the 1 FP32 DFL Conv node, excluding QDQ runtime "
    "overhead. GMACs and GFLOPs use decimal 1e9 scaling."
)
CONVENTIONS = {
    "batch_size": 1,
    "mac_definition": "Conv-only: N * Cout * Hout * Wout * (Cin / groups) * Kh * Kw",
    "flops_per_mac": 2,
    "giga_divisor": GIGA,
    "bias_adds_included_in_flops": False,
    "dfl_included_in_learned_params": False,
    "dfl_conv_node": DFL_NODE_NAME,
    "non_conv_ops_included_in_flops": False,
    "qdq_ops_included_in_flops": False,
}


def load_sha256sums(root=ROOT):
    path = Path(root) / "SHA256SUMS"
    checks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        checks[rel.strip()] = digest.strip()
    return checks


def _static_dims(tensor_type):
    if not tensor_type.HasField("shape"):
        return None
    dims = []
    for dim in tensor_type.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _conv_attrs(node):
    attrs = {}
    for attr in node.attribute:
        if attr.type == AttributeProto.INT:
            attrs[attr.name] = int(attr.i)
        elif attr.type == AttributeProto.INTS:
            attrs[attr.name] = tuple(int(v) for v in attr.ints)
        elif attr.type == AttributeProto.STRING:
            attrs[attr.name] = attr.s.decode("utf-8")
    auto_pad = attrs.get("auto_pad", "NOTSET")
    if auto_pad != "NOTSET":
        raise ValueError(f"Unsupported auto_pad={auto_pad!r} on Conv {node.name}")
    return {
        "group": attrs.get("group", 1),
        "strides": attrs.get("strides", (1, 1)),
        "dilations": attrs.get("dilations", (1, 1)),
        "pads": attrs.get("pads", (0, 0, 0, 0)),
    }


def _trace_dequant(tensor_name, producers):
    producer = producers.get(tensor_name)
    if producer is not None and producer.op_type == "DequantizeLinear":
        return producer.input[0], True
    return tensor_name, False


def _is_dfl_constant_conv(node, weight_arr, bias_name, is_quantized):
    if node.name != DFL_NODE_NAME:
        return False
    expected = np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1)
    if (
        bias_name is not None
        or is_quantized
        or weight_arr.dtype != np.float32
        or weight_arr.shape != (1, 16, 1, 1)
        or not np.array_equal(weight_arr, expected)
    ):
        raise ValueError(
            f"Unexpected DFL Conv configuration on {node.name}: "
            f"shape={weight_arr.shape}, dtype={weight_arr.dtype}, "
            f"bias={bias_name!r}, quantized={is_quantized}"
        )
    return True


def _mac_summary(macs):
    flops = 2 * macs
    return {
        "macs": macs,
        "gmacs": round(macs / GIGA, 9),
        "flops": flops,
        "gflops": round(flops / GIGA, 9),
    }


def analyze_model(path, *, expected_sha256=None, rel_path=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {rel_path or path.name}: "
            f"expected {expected_sha256}, got {digest}"
        )

    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_inference.infer_shapes(
        model, check_type=True, strict_mode=True, data_prop=True
    )
    graph = inferred.graph

    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"Expected single input and single output, got "
            f"{len(graph.input)} inputs and {len(graph.output)} outputs"
        )

    shapes = {}
    for value_info in list(graph.input) + list(graph.output) + list(graph.value_info):
        dims = _static_dims(value_info.type.tensor_type)
        if dims is not None:
            shapes[value_info.name] = dims

    initializers = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    for name, arr in initializers.items():
        shapes[name] = tuple(int(d) for d in arr.shape)

    input_shape = shapes.get(graph.input[0].name)
    output_shape = shapes.get(graph.output[0].name)
    if input_shape is None or len(input_shape) != 4:
        raise ValueError(f"Expected static 4D NCHW input, got {input_shape!r}")
    if output_shape is None:
        raise ValueError("Missing static output shape")

    producers = {}
    for node in graph.node:
        for out in node.output:
            if out:
                producers[out] = node

    op_counts = dict(sorted(Counter(node.op_type for node in graph.node).items()))
    uncounted_op_counts = {op: count for op, count in op_counts.items() if op != "Conv"}
    unexpected_mac_ops = {
        op: count for op, count in op_counts.items() if op in OTHER_MAC_OPS
    }

    learned_weight_names = set()
    learned_bias_names = set()
    dfl_weight_names = set()
    weight_dtypes = set()
    bias_dtypes = set()

    conv_nodes_total = 0
    learned_conv_nodes = 0
    dfl_conv_nodes = 0
    quantized_conv_nodes = 0
    fp32_conv_nodes = 0

    learned_conv_macs = 0
    dfl_conv_macs = 0
    quantized_conv_macs = 0
    fp32_conv_macs = 0
    conv_bias_adds = 0

    for node in graph.node:
        if node.op_type != "Conv":
            continue
        conv_nodes_total += 1

        x_name = node.input[0]
        w_name = node.input[1]
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
        y_name = node.output[0]

        w_src, w_quantized = _trace_dequant(w_name, producers)
        b_src, b_quantized = (
            _trace_dequant(b_name, producers) if b_name is not None else (None, False)
        )
        _, x_quantized = _trace_dequant(x_name, producers)
        is_quantized = w_quantized or x_quantized
        if w_quantized != x_quantized:
            raise ValueError(
                f"Asymmetric QDQ inputs on Conv {node.name}: "
                f"x_quantized={x_quantized}, w_quantized={w_quantized}"
            )
        if b_name is not None and is_quantized and not b_quantized:
            raise ValueError(f"Expected quantized bias on QDQ Conv {node.name}")

        if w_src not in initializers:
            raise ValueError(f"Conv {node.name} weight {w_src!r} is not an initializer")
        w_arr = initializers[w_src]
        b_arr = initializers[b_src] if b_src is not None else None
        if b_src is not None and b_arr is None:
            raise ValueError(f"Conv {node.name} bias {b_src!r} is not an initializer")

        x_shape = shapes.get(x_name)
        y_shape = shapes.get(y_name)
        if x_shape is None or len(x_shape) != 4 or y_shape is None or len(y_shape) != 4:
            raise ValueError(
                f"Missing 4D shapes on Conv {node.name}: x={x_shape!r}, y={y_shape!r}"
            )
        if w_arr.ndim != 4:
            raise ValueError(
                f"Expected 4D Conv weight on {node.name}, got {w_arr.shape}"
            )

        attrs = _conv_attrs(node)
        group = attrs["group"]
        sh, sw = attrs["strides"]
        dh, dw = attrs["dilations"]
        pt, pl, pb, pr = attrs["pads"]

        n_in, c_in, h_in, w_in = x_shape
        c_out, c_in_per_group, kh, kw = w_arr.shape
        n_out, c_out_y, h_out, w_out = y_shape

        if n_in != n_out or c_out != c_out_y or c_in != c_in_per_group * group:
            raise ValueError(
                f"Inconsistent Conv dimensions on {node.name}: "
                f"x={x_shape}, w={w_arr.shape}, y={y_shape}, group={group}"
            )
        exp_h = (h_in + pt + pb - dh * (kh - 1) - 1) // sh + 1
        exp_w = (w_in + pl + pr - dw * (kw - 1) - 1) // sw + 1
        if (h_out, w_out) != (exp_h, exp_w):
            raise ValueError(
                f"Conv output shape mismatch on {node.name}: "
                f"inferred {(h_out, w_out)} != formula {(exp_h, exp_w)}"
            )
        if b_arr is not None and b_arr.shape != (c_out,):
            raise ValueError(
                f"Unexpected bias shape on {node.name}: {b_arr.shape} vs ({c_out},)"
            )

        macs = int(n_out * c_out * h_out * w_out * c_in_per_group * kh * kw)
        bias_adds = int(n_out * c_out * h_out * w_out) if b_arr is not None else 0
        conv_bias_adds += bias_adds

        if is_quantized:
            quantized_conv_nodes += 1
            quantized_conv_macs += macs
        else:
            fp32_conv_nodes += 1
            fp32_conv_macs += macs

        if _is_dfl_constant_conv(node, w_arr, b_src, is_quantized):
            dfl_conv_nodes += 1
            dfl_conv_macs += macs
            dfl_weight_names.add(w_src)
        else:
            learned_conv_nodes += 1
            learned_conv_macs += macs
            learned_weight_names.add(w_src)
            weight_dtypes.add(str(w_arr.dtype))
            if b_src is not None:
                learned_bias_names.add(b_src)
                bias_dtypes.add(str(b_arr.dtype))

    qdq_scale_names = set()
    qdq_zp_names = set()
    for node in graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            if len(node.input) > 1 and node.input[1] in initializers:
                qdq_scale_names.add(node.input[1])
            if len(node.input) > 2 and node.input[2] in initializers:
                qdq_zp_names.add(node.input[2])

    role_sets = [
        learned_weight_names,
        learned_bias_names,
        dfl_weight_names,
        qdq_scale_names,
        qdq_zp_names,
    ]
    seen = set()
    for role_set in role_sets:
        overlap = seen & role_set
        if overlap:
            raise ValueError(
                f"Initializer assigned multiple roles: {sorted(overlap)[:5]}"
            )
        seen |= role_set
    other_init_names = set(initializers) - seen

    def _sum_elems(names):
        return int(sum(initializers[n].size for n in names))

    learned_conv_weights = _sum_elems(learned_weight_names)
    learned_conv_biases = _sum_elems(learned_bias_names)
    fused_learned_total = learned_conv_weights + learned_conv_biases
    dfl_constant_elements = _sum_elems(dfl_weight_names)
    qdq_scale_elements = _sum_elems(qdq_scale_names)
    qdq_zp_elements = _sum_elems(qdq_zp_names)
    other_init_elements = _sum_elems(other_init_names)
    all_init_elements = int(sum(arr.size for arr in initializers.values()))
    all_init_bytes = int(sum(arr.nbytes for arr in initializers.values()))

    if (
        fused_learned_total
        + dfl_constant_elements
        + qdq_scale_elements
        + qdq_zp_elements
        + other_init_elements
        != all_init_elements
    ):
        raise ValueError("Initializer element accounting mismatch")

    const_node_count = 0
    const_node_elements = 0
    const_node_bytes = 0
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        const_node_count += 1
        for attr in node.attribute:
            if attr.name == "value":
                arr = numpy_helper.to_array(attr.t)
                const_node_elements += int(arr.size)
                const_node_bytes += int(arr.nbytes)

    metadata = {prop.key: prop.value for prop in model.metadata_props}
    opset = next((int(o.version) for o in model.opset_import if o.domain == ""), None)
    size = int(input_shape[2]) if input_shape[2] == input_shape[3] else None
    precision = "int8" if quantized_conv_nodes > 0 else "fp32"
    conv_all_macs = learned_conv_macs + dfl_conv_macs
    if conv_all_macs != quantized_conv_macs + fp32_conv_macs:
        raise ValueError("Conv MAC accounting mismatch")

    return {
        "file": rel_path or path.name,
        "sha256": digest,
        "bytes": len(raw),
        "size": size,
        "precision": precision,
        "ir_version": int(model.ir_version),
        "opset": opset,
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "description": metadata.get("description", ""),
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "graph": {
            "nodes": len(graph.node),
            "initializers": len(graph.initializer),
            "conv_nodes": {
                "total": conv_nodes_total,
                "learned": learned_conv_nodes,
                "dfl_constant": dfl_conv_nodes,
                "quantized": quantized_conv_nodes,
                "fp32": fp32_conv_nodes,
            },
            "op_counts": op_counts,
            "uncounted_op_counts": uncounted_op_counts,
            "unexpected_mac_ops": unexpected_mac_ops,
        },
        "parameters": {
            "fused_learned_total": fused_learned_total,
            "learned_conv_weights": learned_conv_weights,
            "learned_conv_biases": learned_conv_biases,
            "weight_dtype": (
                None
                if not weight_dtypes
                else next(iter(weight_dtypes))
                if len(weight_dtypes) == 1
                else sorted(weight_dtypes)
            ),
            "bias_dtype": (
                None
                if not bias_dtypes
                else next(iter(bias_dtypes))
                if len(bias_dtypes) == 1
                else sorted(bias_dtypes)
            ),
            "dfl_constant_elements": dfl_constant_elements,
            "all_conv_elements": fused_learned_total + dfl_constant_elements,
            "qdq_scale_tensors": len(qdq_scale_names),
            "qdq_scale_elements": qdq_scale_elements,
            "qdq_zero_point_tensors": len(qdq_zp_names),
            "qdq_zero_point_elements": qdq_zp_elements,
            "qdq_total_elements": qdq_scale_elements + qdq_zp_elements,
            "other_initializer_elements": other_init_elements,
            "all_initializer_elements": all_init_elements,
            "all_initializer_bytes": all_init_bytes,
            "constant_node_count": const_node_count,
            "constant_node_elements": const_node_elements,
            "constant_node_bytes": const_node_bytes,
        },
        "compute": {
            "conv_all": _mac_summary(conv_all_macs),
            "conv_learned": _mac_summary(learned_conv_macs),
            "conv_dfl": _mac_summary(dfl_conv_macs),
            "conv_quantized": _mac_summary(quantized_conv_macs),
            "conv_fp32": _mac_summary(fp32_conv_macs),
            "conv_bias_adds": conv_bias_adds,
        },
    }


def build_report(root=ROOT, *, family="cmu"):
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family!r}")
    spec = FAMILIES[family]
    root = Path(root)
    checks = load_sha256sums(root)
    models = {}
    for size, precision in spec["exports"]:
        key = f"{spec['key_prefix']}{size}-{precision}"
        rel_path = f"models/{spec['prefix']}-{size}-{precision}.onnx"
        entry = analyze_model(
            root / rel_path,
            expected_sha256=checks[rel_path],
            rel_path=rel_path,
        )
        expected_anchors = sum((size // s) ** 2 for s in (8, 16, 32))
        if entry["size"] != size or entry["precision"] != precision:
            raise ValueError(
                f"Export {key} metadata mismatch: "
                f"size={entry['size']}, precision={entry['precision']}"
            )
        if entry["output_shape"] != [1, 5, expected_anchors]:
            raise ValueError(
                f"Unexpected output shape for {key}: {entry['output_shape']}"
            )
        if entry["graph"]["unexpected_mac_ops"]:
            raise ValueError(
                f"Unexpected non-Conv MAC ops in {key}: {entry['graph']['unexpected_mac_ops']}"
            )
        if entry["parameters"]["other_initializer_elements"] != 0:
            raise ValueError(
                f"Unclassified initializers in {key}: "
                f"{entry['parameters']['other_initializer_elements']}"
            )
        models[key] = entry
    return {
        "protocol": PROTOCOL,
        "conventions": CONVENTIONS,
        "models": models,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=tuple(FAMILIES),
        default="cmu",
        help="Shipped model family to analyze when --model is not given.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Analyze a single ONNX file instead of a shipped export family.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the JSON report to this path instead of stdout.",
    )
    parser.add_argument(
        "--check",
        type=Path,
        help="Verify that recomputed output matches an existing JSON report.",
    )
    args = parser.parse_args(argv)

    if args.model is not None and args.check is not None:
        parser.error("--model cannot be combined with --check")

    payload = (
        analyze_model(args.model)
        if args.model is not None
        else build_report(ROOT, family=args.family)
    )
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"

    if args.check is not None:
        existing = json.loads(args.check.read_text(encoding="utf-8"))
        if existing != payload:
            print(
                f"Complexity report mismatch against {args.check}",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
