"""Capture live training-environment versions and inspect verified shipped provenance.

Run before or after `training/train.py` in your training environment to record
Python, package, ONNX Runtime provider, and CUDA/GPU versions without leaking
local filesystem paths or hostnames:
    python training/environment.py --mode runtime --output runs/environment.json

Inspect only versions verifiably recorded in this repository's committed files
and shipped ONNX metadata (without inventing unrecorded historical fields):
    python training/environment.py --mode shipped
"""

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ((320, "int8"), (320, "fp32"), (256, "int8"), (256, "fp32"))
TRACKED_PACKAGES = (
    "numpy",
    "onnxruntime",
    "Pillow",
    "onnx",
    "torch",
    "torchvision",
    "ultralytics",
    "PyYAML",
    "protobuf",
)
UNRECORDED_HISTORICAL_FIELDS = [
    "colab_gpu_model",
    "nvidia_driver_version",
    "cuda_toolkit_version",
    "cudnn_version",
    "training_os_and_kernel",
    "training_python_version",
    "torch_cuda_wheel_tag",
    "torchvision_version",
    "pyyaml_version",
]


def parse_requirements(path):
    """Parse pinned/unpinned requirement lines without expanding `-r` includes."""
    pins = {}
    includes = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            includes.append(line[3:].strip())
        elif "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip()] = ver.strip()
        else:
            pins[line] = None
    return {"includes": includes, "packages": pins}


def _installed_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_runtime_env():
    """Capture current environment versions safely (no hostnames, users, or paths)."""
    packages = {pkg: _installed_version(pkg) for pkg in TRACKED_PACKAGES}

    ort_providers = None
    if importlib.util.find_spec("onnxruntime") is not None:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())

    torch_cuda = {"torch_installed": False, "cuda_available": False}
    if importlib.util.find_spec("torch") is not None:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        devices = []
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_bytes": int(props.total_memory),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
        cudnn_ver = (
            int(torch.backends.cudnn.version())
            if torch.backends.cudnn.is_available() and torch.backends.cudnn.version()
            else None
        )
        torch_cuda = {
            "torch_installed": True,
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": cudnn_ver,
            "device_count": len(devices),
            "devices": devices,
        }

    return {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "packages": packages,
        "onnxruntime_providers": ort_providers,
        "torch_cuda": torch_cuda,
    }


def extract_shipped_provenance(root=ROOT):
    """Extract only versions verifiably present in committed repo files and ONNX headers."""
    root = Path(root)
    inf_req = parse_requirements(root / "requirements.txt")
    train_req_path = root / "training" / "requirements.txt"
    train_req = parse_requirements(train_req_path) if train_req_path.is_file() else None

    results_path = root / "benchmarks" / "historical" / "results.json"
    results = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if results_path.is_file()
        else {}
    )
    dataset = results.get("dataset", {})

    onnx_models = {}
    onnx_inspected = False
    if importlib.util.find_spec("onnx") is not None:
        import onnx

        onnx_inspected = True
        for size, precision in EXPORTS:
            key = f"{size}-{precision}"
            model_path = root / "models" / f"plate-{key}.onnx"
            if not model_path.is_file():
                continue
            model = onnx.load(str(model_path))
            props = {p.key: p.value for p in model.metadata_props}
            opset = next(
                (int(o.version) for o in model.opset_import if o.domain == ""), None
            )
            onnx_models[key] = {
                "ir_version": int(model.ir_version),
                "opset": opset,
                "producer_name": model.producer_name,
                "producer_version": model.producer_version,
                "ultralytics_version": props.get("version"),
                "export_date_utc": props.get("date"),
                "description": props.get("description"),
            }

    fp32_torch_versions = sorted(
        {
            info["producer_version"]
            for key, info in onnx_models.items()
            if key.endswith("-fp32") and info.get("producer_name") == "pytorch"
        }
    )
    ultralytics_versions = sorted(
        {
            v
            for v in (
                [dataset.get("ultralytics")]
                + [info.get("ultralytics_version") for info in onnx_models.values()]
            )
            if v
        }
    )

    packaging = json.loads(
        (root / "benchmarks" / "results" / "packaging.json").read_text(encoding="utf-8")
    )
    recorded_original_sha256 = {}
    for size_key, entry in results.get("models", {}).items():
        if "original_sha256" in entry:
            recorded_original_sha256[f"{size_key}-int8"] = entry["original_sha256"]

    return {
        "inference_requirements": inf_req["packages"],
        "training_requirements": train_req,
        "verified_from_artifacts": {
            "onnx_metadata_inspected": onnx_inspected,
            "torch_export_producer_versions": fp32_torch_versions,
            "ultralytics_versions": ultralytics_versions,
            "dataset_sha256": dataset.get("sha256"),
            "recorded_original_int8_sha256": recorded_original_sha256,
            "pre_packaging_sha256": {
                key: report["pre_sha256"] for key, report in packaging["models"].items()
            },
            "models": onnx_models,
        },
        "unrecorded_historical_fields": list(UNRECORDED_HISTORICAL_FIELDS),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "runtime", "shipped"),
        default="all",
        help="Capture current runtime, extract shipped provenance, or both.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write JSON output to this path instead of stdout.",
    )
    args = parser.parse_args(argv)

    if args.mode == "runtime":
        payload = capture_runtime_env()
    elif args.mode == "shipped":
        payload = extract_shipped_provenance(ROOT)
    else:
        payload = {
            "runtime": capture_runtime_env(),
            "shipped": extract_shipped_provenance(ROOT),
        }

    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
