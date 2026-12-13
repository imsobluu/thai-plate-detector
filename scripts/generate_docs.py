"""Deterministically generate benchmark tables and Hugging Face model-index metadata.

Reads committed benchmark JSON reports under ``benchmarks/results/`` and
``benchmarks/historical/`` (with CLI overrides for staging) and updates:

- ``<!-- BEGIN GENERATED: ... -->`` / ``<!-- END GENERATED: ... -->`` blocks in
  ``README.md``, ``docs/MODEL_CARD.md``, ``docs/BENCHMARKS.md``, and
  ``docs/REFERENCE.md``.
- The YAML frontmatter (including all 12 exports' ``model-index`` evaluation
  records) in ``docs/MODEL_CARD.md``.

Run ``python scripts/generate_docs.py`` to regenerate in place, or
``python scripts/generate_docs.py --check`` in CI to fail if any generated
section is out of sync with the JSON reports.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_SLUG = "imsobluu/thai-plate-detector"
GITHUB_BLOB_BASE = f"https://github.com/{REPO_SLUG}/blob/main"
HF_RESOLVE_BASE = f"https://huggingface.co/{REPO_SLUG}/resolve/main"
VRP_DATASET_REVISION = "a51194c739991abb50ac8afe14704aa99a66cf51"

RESULTS_FILES = (
    "accuracy.json",
    "complexity.json",
    "external.json",
    "reference.json",
    "vrp-complexity.json",
    "vrp-test.json",
    "vrp-reference.json",
)
HISTORICAL_FILES = (
    "comparison.json",
    "results.json",
    "sensitivity.json",
    "transfer.json",
)

CMU_EXPORTS: tuple[tuple[str, str, int, str], ...] = (
    ("320-int8", "plate-320-int8", 320, "int8"),
    ("320-fp32", "plate-320-fp32", 320, "fp32"),
    ("256-int8", "plate-256-int8", 256, "int8"),
    ("256-fp32", "plate-256-fp32", 256, "fp32"),
)

VRP_EXPORTS: tuple[tuple[str, int, str], ...] = (
    ("vrp-256-int8", 256, "int8"),
    ("vrp-256-fp32", 256, "fp32"),
    ("vrp-320-int8", 320, "int8"),
    ("vrp-320-fp32", 320, "fp32"),
    ("vrp-480-int8", 480, "int8"),
    ("vrp-480-fp32", 480, "fp32"),
    ("vrp-640-int8", 640, "int8"),
    ("vrp-640-fp32", 640, "fp32"),
)

YOLOV9_ORDER: tuple[tuple[str, str], ...] = (
    ("320-int8", "plate-320-int8"),
    ("320-fp32", "plate-320-fp32"),
    ("256-int8", "plate-256-int8"),
    ("256-fp32", "plate-256-fp32"),
    ("256-v9", "YOLOv9-T 256"),
    ("384-v9", "YOLOv9-T 384"),
)

METRIC_SPEC: tuple[tuple[str, str, str], ...] = (
    ("map50", "mAP@50", "map50"),
    ("map75", "mAP@75", "map75"),
    ("map", "mAP@50-95", "map50_95"),
    ("ar100", "AR@100", "ar100"),
    ("precision", "Precision (score > 0.05)", "precision"),
    ("recall", "Recall (score > 0.05)", "recall"),
    ("f1", "F1 (score > 0.05)", "f1"),
)

TARGET_DOCS = (
    "README.md",
    "docs/MODEL_CARD.md",
    "docs/BENCHMARKS.md",
    "docs/REFERENCE.md",
)

MARKER_RE = re.compile(
    r"(<!-- BEGIN GENERATED: ([a-z0-9-]+) -->\n)(.*?)(<!-- END GENERATED: \2 -->)",
    re.DOTALL,
)
ANY_MARKER_RE = re.compile(r"<!-- (BEGIN|END) GENERATED: ([a-z0-9-]+) -->")


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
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


def _betainc(a: float, b: float, x: float) -> float:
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


def _invert_betainc(a: float, b: float, target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"Expected 0 <= k <= n with n > 0, got k={k}, n={n}")
    low = 0.0 if k == 0 else _invert_betainc(k, n - k + 1, alpha / 2.0)
    high = 1.0 if k == n else _invert_betainc(k + 1, n - k, 1.0 - alpha / 2.0)
    return low, high


def pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def pct_ci(low: float, high: float, *, compact: bool = False) -> str:
    if compact:
        return f"{low * 100.0:.2f}–{high * 100.0:.2f}%"
    return f"{low * 100.0:.2f}%–{high * 100.0:.2f}%"


def mib(byte_count: int) -> str:
    return f"{byte_count / (1024**2):.2f}"


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required benchmark JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_sha256sums(root: Path) -> dict[str, str]:
    manifest_path = root / "SHA256SUMS"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing checksum manifest: {manifest_path}")
    checks: dict[str, str] = {}
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, rel = line.split()
        checks[rel] = digest
    return checks


def load_reports(results_dir: Path, historical_dir: Path) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for name in RESULTS_FILES:
        reports[name] = load_json(results_dir / name)
    for name in HISTORICAL_FILES:
        reports[name] = load_json(historical_dir / name)
    return reports


def verify_report_digests(root: Path, reports: dict[str, Any]) -> None:
    """Confirm every model SHA-256 recorded in benchmark reports matches SHA256SUMS."""
    manifest = load_sha256sums(root)
    mismatches: list[str] = []

    def check(source: str, model_key: str, actual: str, rel_model: str) -> None:
        expected = manifest.get(rel_model)
        if expected is None:
            mismatches.append(f"{source} ({model_key}): {rel_model} absent from SHA256SUMS")
        elif actual != expected:
            mismatches.append(
                f"{source} ({model_key}): digest {actual[:12]} != SHA256SUMS {expected[:12]}"
            )

    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        rel = f"models/{export_name}.onnx"
        check("accuracy.json", cmu_key, reports["accuracy.json"]["models"][cmu_key]["sha256"], rel)
        check("external.json", cmu_key, reports["external.json"]["models"][cmu_key]["sha256"], rel)
        check(
            "complexity.json",
            cmu_key,
            reports["complexity.json"]["models"][cmu_key]["sha256"],
            rel,
        )
        check(
            "reference.json",
            f"cmu-{cmu_key}",
            reports["reference.json"]["models"][f"cmu-{cmu_key}"]["sha256"],
            rel,
        )
        check(
            "comparison.json",
            cmu_key,
            reports["comparison.json"]["models"][cmu_key]["sha256"],
            rel,
        )
        check(
            "sensitivity.json",
            cmu_key,
            reports["sensitivity.json"]["models"][cmu_key]["sha256"],
            rel,
        )

    for vrp_name, _, _ in VRP_EXPORTS:
        rel = f"models/{vrp_name}.onnx"
        check(
            "vrp-complexity.json",
            vrp_name,
            reports["vrp-complexity.json"]["models"][vrp_name]["sha256"],
            rel,
        )
        check("vrp-test.json", vrp_name, reports["vrp-test.json"][vrp_name]["sha256"], rel)
        check(
            "reference.json",
            vrp_name,
            reports["reference.json"]["models"][vrp_name]["sha256"],
            rel,
        )

    reference = reports["vrp-reference.json"]["models"]
    if reference["rtdetr"]["sha256"] != reports["reference.json"]["models"]["rtdetr"]["sha256"]:
        raise ValueError("RT-DETR reference changed between datasets")
    for name, _, precision in VRP_EXPORTS:
        if precision == "int8":
            check("vrp-reference.json", name, reference[name]["sha256"], f"models/{name}.onnx")

    if mismatches:
        joined = "\n  - ".join(mismatches)
        raise ValueError(f"Benchmark report digest mismatch against SHA256SUMS:\n  - {joined}")


def render_table(headers: list[str], alignments: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(alignments) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def format_export_link(export_name: str, link_mode: str, *, is_default: bool = False) -> str:
    rel = f"models/{export_name}.onnx"
    if link_mode == "github":
        url = rel
    elif link_mode == "docs":
        url = f"../{rel}"
    elif link_mode == "hf":
        url = f"{HF_RESOLVE_BASE}/{rel}"
    else:
        raise ValueError(f"Unknown link_mode: {link_mode}")
    suffix = " *(default)*" if is_default else ""
    return f"[`{export_name}`]({url}){suffix}"


def build_unified_table(reports: dict[str, Any], link_mode: str) -> str:
    first_col = "Download" if link_mode == "hf" else "Export"
    headers = [
        first_col,
        "Family",
        "Size (MiB)",
        "Conv GFLOPs",
        "CMU valid AP50 / AP50–95",
        "VRP test AP50 / AP50–95",
        "VRP P / R / F1 (`> 0.05`)",
        "Shared CMU-52 mean / p95 (ms)",
        "Shared CMU-52 Peak RSS (MiB)",
    ]
    alignments = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []

    cx_cmu = reports["complexity.json"]["models"]
    cx_vrp = reports["vrp-complexity.json"]["models"]
    ref_models = reports["reference.json"]["models"]
    ext_models = reports["external.json"]["models"]
    vrp_test = reports["vrp-test.json"]

    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        cx = cx_cmu[cmu_key]
        ref = ref_models[f"cmu-{cmu_key}"]
        vrp = ext_models[cmu_key]["vrp"]
        cmu_m = ref["metrics"]
        rows.append(
            [
                format_export_link(
                    export_name, link_mode, is_default=(export_name == "plate-320-int8")
                ),
                "CMU",
                mib(cx["bytes"]),
                f"{cx['compute']['conv_all']['gflops']:.3f}",
                f"{pct(cmu_m['map50'])} / {pct(cmu_m['map50_95'])}",
                f"{pct(vrp['map50'])} / {pct(vrp['map50_95'])}",
                f"{pct(vrp['precision'])} / {pct(vrp['recall'])} / {pct(vrp['f1'])}",
                f"{ref['mean_ms']:.1f} / {ref['p95_ms']:.1f}",
                f"{ref['peak_rss_mib']:.1f}",
            ]
        )

    for vrp_name, _, _ in VRP_EXPORTS:
        cx = cx_vrp[vrp_name]
        ref = ref_models[vrp_name]
        vrp = vrp_test[vrp_name]
        cmu_m = ref["metrics"]
        rows.append(
            [
                format_export_link(vrp_name, link_mode),
                "VRP",
                mib(cx["bytes"]),
                f"{cx['compute']['conv_all']['gflops']:.3f}",
                f"{pct(cmu_m['map50'])} / {pct(cmu_m['map50_95'])}",
                f"{pct(vrp['map50'])} / {pct(vrp['map50_95'])}",
                f"{pct(vrp['precision'])} / {pct(vrp['recall'])} / {pct(vrp['f1'])}",
                f"{ref['mean_ms']:.1f} / {ref['p95_ms']:.1f}",
                f"{ref['peak_rss_mib']:.1f}",
            ]
        )

    return render_table(headers, alignments, rows)


def build_vrp_test_table(reports: dict[str, Any], link_mode: str) -> str:
    first_col = "Download" if link_mode == "hf" else "Export"
    headers = [
        first_col,
        "mAP@50",
        "mAP@75",
        "mAP@50–95",
        "AR@100",
        "Precision",
        "Recall (TP/902)",
        "Recall 95% CI",
        "FP",
        "F1",
    ]
    alignments = ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    vrp_test = reports["vrp-test.json"]
    rows: list[list[str]] = []
    for vrp_name, _, _ in VRP_EXPORTS:
        r = vrp_test[vrp_name]
        ci = r["recall_ci95"]
        rows.append(
            [
                format_export_link(vrp_name, link_mode),
                pct(r["map50"]),
                pct(r["map75"]),
                pct(r["map50_95"]),
                pct(r["ar100"]),
                pct(r["precision"]),
                f"{pct(r['recall'])} ({r['tp']}/{r['plates']})",
                pct_ci(ci["low"], ci["high"]),
                str(r["fp"]),
                pct(r["f1"]),
            ]
        )
    return render_table(headers, alignments, rows)


def build_vrp_by_size_table(reports: dict[str, Any]) -> str:
    ext_models = reports["external.json"]["models"]
    vrp_test = reports["vrp-test.json"]
    sample_sizes = vrp_test[VRP_EXPORTS[0][0]]["coco_by_size"]
    headers = [
        "Export",
        "VRP evaluation status",
        f"Small (`{sample_sizes['small']['plates']}`)",
        f"Medium (`{sample_sizes['medium']['plates']}`)",
        f"Large (`{sample_sizes['large']['plates']}`)",
    ]
    alignments = ["---", "---", "---:", "---:", "---:"]
    rows: list[list[str]] = []

    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        sz = ext_models[cmu_key]["vrp"]["coco_by_size"]
        rows.append(
            [
                f"`{export_name}`",
                "Zero-shot",
                pct(sz["small"]["map50_95"]),
                pct(sz["medium"]["map50_95"]),
                pct(sz["large"]["map50_95"]),
            ]
        )

    for vrp_name, _, _ in VRP_EXPORTS:
        sz = vrp_test[vrp_name]["coco_by_size"]
        rows.append(
            [
                f"`{vrp_name}`",
                "In-domain test",
                pct(sz["small"]["map50_95"]),
                pct(sz["medium"]["map50_95"]),
                pct(sz["large"]["map50_95"]),
            ]
        )

    return render_table(headers, alignments, rows)


def build_cmu_accuracy_table(reports: dict[str, Any]) -> str:
    acc_models = reports["accuracy.json"]["models"]
    headers = [
        "Split",
        "Export",
        "mAP@50",
        "mAP@75",
        "mAP@50–95",
        "AR@100",
        "Precision",
        "Recall (TP/N)",
        "Recall 95% CI",
        "FP",
        "F1",
    ]
    alignments = [
        "---",
        "---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    ]
    rows: list[list[str]] = []
    for split_key, split_label in (("valid", "Validation"), ("test", "Test")):
        for cmu_key, export_name, _, _ in CMU_EXPORTS:
            r = acc_models[cmu_key][split_key]
            lo, hi = clopper_pearson(r["tp"], r["plates"])
            rows.append(
                [
                    f"{split_label} (`N = {r['plates']}`)",
                    f"`{export_name}`",
                    pct(r["map50"]),
                    pct(r["map75"]),
                    pct(r["map50_95"]),
                    pct(r["ar100"]),
                    pct(r["precision"]),
                    f"{pct(r['recall'])} ({r['tp']}/{r['plates']})",
                    pct_ci(lo, hi),
                    str(r["fp"]),
                    pct(r["f1"]),
                ]
            )
    return render_table(headers, alignments, rows)


def build_cmu_threshold_sweep_table(reports: dict[str, Any]) -> str:
    models = reports["results.json"]["models"]
    n_plates = int(models["320"]["valid"]["plates"])
    cutoffs_320 = models["320"]["validation_cutoffs"]
    cutoffs_256 = models["256"]["validation_cutoffs"]
    ordered_keys = sorted(cutoffs_320.keys(), key=float, reverse=True)

    headers = [
        "Threshold (`score >`)",
        f"320 INT8 TP/{n_plates}",
        "320 INT8 FP",
        "320 INT8 P",
        "320 INT8 R (95% CI)",
        "320 INT8 F1",
        f"256 INT8 TP/{n_plates}",
        "256 INT8 FP",
        "256 INT8 P",
        "256 INT8 R (95% CI)",
        "256 INT8 F1",
    ]
    alignments = [
        "---:",
        "---:",
        "---:",
        "---:",
        "---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---",
        "---:",
    ]

    def fmt_side(entry: dict[str, int]) -> list[str]:
        tp = int(entry["matched"])
        fp = int(entry["extra"])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / n_plates
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        lo, hi = clopper_pearson(tp, n_plates)
        return [
            f"{tp}/{n_plates}",
            str(fp),
            pct(precision),
            f"{pct(recall)} ({pct_ci(lo, hi, compact=True)})",
            pct(f1),
        ]

    rows: list[list[str]] = []
    for key in ordered_keys:
        val = float(key)
        is_default = math.isclose(val, 0.05, abs_tol=1e-9)
        label = f"{val:.3f}"
        cells = fmt_side(cutoffs_320[key]) + fmt_side(cutoffs_256[key])
        if is_default:
            rows.append([f"**{label}** *(default)*", *[f"**{c}**" for c in cells]])
        else:
            rows.append([label, *cells])
    return render_table(headers, alignments, rows)


def build_cmu_external_table(reports: dict[str, Any], dataset: str, subset: str | None = None) -> str:
    ext_models = reports["external.json"]["models"]
    sample = ext_models[CMU_EXPORTS[0][0]][dataset]
    if subset is not None:
        sample = sample[subset]
    n_plates = sample["plates"]
    headers = [
        "Export",
        "mAP@50",
        "mAP@75",
        "mAP@50–95",
        "AR@100",
        "Precision",
        f"Recall (TP/{n_plates})",
        "Recall 95% CI",
        "FP",
        "F1",
    ]
    alignments = ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        r = ext_models[cmu_key][dataset]
        if subset is not None:
            r = r[subset]
        ci = r["recall_ci95"]
        rows.append(
            [
                f"`{export_name}`",
                pct(r["map50"]),
                pct(r["map75"]),
                pct(r["map50_95"]),
                pct(r["ar100"]),
                pct(r["precision"]),
                f"{pct(r['recall'])} ({r['tp']}/{r['plates']})",
                pct_ci(ci["low"], ci["high"]),
                str(r["fp"]),
                pct(r["f1"]),
            ]
        )
    return render_table(headers, alignments, rows)


def build_au_sensitivity_table(reports: dict[str, Any]) -> str:
    models = reports["sensitivity.json"]["models"]
    headers = ["Export", "Matches", "Extra boxes", "Recall", "AP50–95"]
    alignments = ["---", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        r = models[cmu_key]
        rows.append(
            [
                f"`{export_name}`",
                str(r["tp"]),
                str(r["fp"]),
                pct(r["recall"]),
                pct(r["map50_95"]),
            ]
        )
    return render_table(headers, alignments, rows)


def build_yolov9_comparison_table(reports: dict[str, Any]) -> str:
    models = reports["comparison.json"]["models"]
    headers = [
        "Model",
        "AP50",
        "AP50–95",
        "Precision",
        "Recall",
        "Graph mean ms",
        "Pipeline mean ms",
        "Median ms",
        "p95 ms",
        "RSS MiB",
    ]
    alignments = ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for key, label in YOLOV9_ORDER:
        r = models[key]
        v = r["valid"]
        rows.append(
            [
                f"`{label}`",
                pct(v["map50"]),
                pct(v["map50_95"]),
                pct(v["precision"]),
                pct(v["recall"]),
                f"{r['graph_ms']['mean']:.1f}",
                f"{r['pipeline_ms']['mean']:.1f}",
                f"{r['pipeline_ms']['median']:.1f}",
                f"{r['pipeline_ms']['p95']:.1f}",
                f"{r['peak_rss_mib']:.1f}",
            ]
        )
    return render_table(headers, alignments, rows)


def build_yolov9_transfer_table(reports: dict[str, Any]) -> str:
    transfer = reports["transfer.json"]
    headers = ["Model", "AP50", "AP50–95", "Precision", "Recall", "F1", "Matches", "Extra boxes"]
    alignments = ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for key, label in YOLOV9_ORDER:
        r = transfer[key]
        rows.append(
            [
                f"`{label}`",
                pct(r["map50"]),
                pct(r["map50_95"]),
                pct(r["precision"]),
                pct(r["recall"]),
                pct(r["f1"]),
                str(r["tp"]),
                str(r["fp"]),
            ]
        )
    return render_table(headers, alignments, rows)


def build_negative_scenes_table(reports: dict[str, Any]) -> str:
    models = reports["comparison.json"]["models"]
    headers = [
        "Model",
        "Natural FPPI",
        "Natural affected",
        "Masked FPPI",
        "Masked affected",
    ]
    alignments = ["---", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for key, label in YOLOV9_ORDER:
        r = models[key]
        bg = r["background"]
        mk = r["masked"]
        rows.append(
            [
                f"`{label}`",
                f"{bg['fppi']:.3f}",
                f"{bg['images_with_boxes']}/{bg['images']}",
                f"{mk['fppi']:.3f}",
                f"{mk['images_with_boxes']}/{mk['images']}",
            ]
        )
    return render_table(headers, alignments, rows)


def vrp_comparison(reports: dict[str, Any], *, counts: bool = False) -> str:
    models = reports["vrp-reference.json"]["models"]
    headers = (
        ["Detector", "Score above", "TP", "FP", "FN", "Precision", "Recall", "F1"]
        if counts else
        ["Detector", "AP50", "AP50–95", "F1 (>0.20)", "Mean (ms)", "p95 (ms)", "Peak RSS (MiB)", "Speedup"]
    )
    rows = []
    for key in ["rtdetr", *(name for name, _, kind in VRP_EXPORTS if kind == "int8")]:
        label = "RT-DETRv2 FP32" if key == "rtdetr" else f"`{key}`"
        row = models[key]
        m = row["metrics"]
        if (m["images"], m["plates"]) != (882, 902):
            raise ValueError(f"Unexpected VRP sample size for {key}")
        if counts:
            for threshold, point in [("0.05", m), ("0.20", row["score_above_020"])]:
                rows.append([label, threshold, str(point["tp"]), str(point["fp"]), str(point["fn"]),
                             pct(point["precision"]), pct(point["recall"]), pct(point["f1"])])
        else:
            rows.append([label, pct(m["map50"]), pct(m["map50_95"]), pct(row["score_above_020"]["f1"]),
                         f"{row['mean_ms']:,.1f}", f"{row['p95_ms']:,.1f}", f"{row['peak_rss_mib']:.1f}",
                         f"{models['rtdetr']['mean_ms'] / row['mean_ms']:.1f}×"])
    return render_table(headers, ["---"] + ["---:"] * (len(headers) - 1), rows)


def build_reference_cmu_table(reports: dict[str, Any]) -> str:
    ref = reports["reference.json"]["models"]
    order: list[tuple[str, str, int, str]] = [
        ("rtdetr", "`RT-DETRv2 FP32` *(external)*", 640, "Transfer"),
        ("cmu-320-int8", "`plate-320-int8` *(default)*", 320, "In-domain"),
        ("cmu-320-fp32", "`plate-320-fp32`", 320, "In-domain"),
        ("cmu-256-int8", "`plate-256-int8`", 256, "In-domain"),
        ("cmu-256-fp32", "`plate-256-fp32`", 256, "In-domain"),
        ("vrp-256-int8", "`vrp-256-int8`", 256, "Transfer"),
        ("vrp-256-fp32", "`vrp-256-fp32`", 256, "Transfer"),
        ("vrp-320-int8", "`vrp-320-int8`", 320, "Transfer"),
        ("vrp-320-fp32", "`vrp-320-fp32`", 320, "Transfer"),
        ("vrp-480-int8", "`vrp-480-int8`", 480, "Transfer"),
        ("vrp-480-fp32", "`vrp-480-fp32`", 480, "Transfer"),
        ("vrp-640-int8", "`vrp-640-int8`", 640, "Transfer"),
        ("vrp-640-fp32", "`vrp-640-fp32`", 640, "Transfer"),
    ]
    headers = [
        "Model",
        "Input",
        "Split status",
        "Precision",
        "Recall (TP/52)",
        "AP50",
        "AP50–95",
        "Mean (ms)",
        "p95 (ms)",
        "Peak RSS (MiB)",
    ]
    alignments = ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    rows: list[list[str]] = []
    for key, label, size, status in order:
        r = ref[key]
        m = r["metrics"]
        rows.append(
            [
                label,
                str(size),
                status,
                pct(m["precision"]),
                f"{pct(m['recall'])} ({m['tp']}/{m['plates']})",
                pct(m["map50"]),
                pct(m["map50_95"]),
                f"{r['mean_ms']:.1f}",
                f"{r['p95_ms']:.1f}",
                f"{r['peak_rss_mib']:.1f}",
            ]
        )
    return render_table(headers, alignments, rows)


def _metric_entries(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": mtype,
            "name": mname,
            "value": round(float(row[jkey]), 4),
            "verified": False,
        }
        for mtype, mname, jkey in METRIC_SPEC
    ]


def _result_block(
    *,
    dataset_name: str,
    dataset_type: str,
    split: str,
    metrics_row: dict[str, Any],
    source_rel: str,
    revision: str | None = None,
) -> dict[str, Any]:
    dataset: dict[str, Any] = {
        "name": dataset_name,
        "type": dataset_type,
        "split": split,
    }
    if revision is not None:
        dataset["revision"] = revision
    return {
        "task": {
            "type": "object-detection",
            "name": "Object Detection",
        },
        "dataset": dataset,
        "metrics": _metric_entries(metrics_row),
        "source": {
            "name": source_rel,
            "url": f"{GITHUB_BLOB_BASE}/{source_rel}",
        },
    }


def build_model_card_frontmatter(reports: dict[str, Any]) -> str:
    acc_models = reports["accuracy.json"]["models"]
    ext_models = reports["external.json"]["models"]
    vrp_test = reports["vrp-test.json"]
    ref_models = reports["reference.json"]["models"]

    model_index: list[dict[str, Any]] = []
    for cmu_key, export_name, _, _ in CMU_EXPORTS:
        model_index.append(
            {
                "name": export_name,
                "results": [
                    _result_block(
                        dataset_name="CMU Thailand License Plates v1 (valid)",
                        dataset_type="cmu-thailand-license-plates-v1",
                        split="valid",
                        metrics_row=acc_models[cmu_key]["valid"],
                        source_rel="benchmarks/results/accuracy.json",
                    ),
                    _result_block(
                        dataset_name="CMU Thailand License Plates v1 (test)",
                        dataset_type="cmu-thailand-license-plates-v1",
                        split="test",
                        metrics_row=acc_models[cmu_key]["test"],
                        source_rel="benchmarks/results/accuracy.json",
                    ),
                    _result_block(
                        dataset_name="Vehicle Registration Plates v1 (test, zero-shot)",
                        dataset_type="keremberke/license-plate-object-detection",
                        split="test",
                        revision=VRP_DATASET_REVISION,
                        metrics_row=ext_models[cmu_key]["vrp"],
                        source_rel="benchmarks/results/external.json",
                    ),
                    _result_block(
                        dataset_name="AU Parking v4 (test, all, zero-shot)",
                        dataset_type="au-parking-v4",
                        split="test",
                        metrics_row=ext_models[cmu_key]["au"]["all"],
                        source_rel="benchmarks/results/external.json",
                    ),
                ],
            }
        )

    for vrp_name, _, _ in VRP_EXPORTS:
        model_index.append(
            {
                "name": vrp_name,
                "results": [
                    _result_block(
                        dataset_name="Vehicle Registration Plates v1 (test)",
                        dataset_type="keremberke/license-plate-object-detection",
                        split="test",
                        revision=VRP_DATASET_REVISION,
                        metrics_row=vrp_test[vrp_name],
                        source_rel="benchmarks/results/vrp-test.json",
                    ),
                    _result_block(
                        dataset_name="CMU Thailand License Plates v1 (valid, transfer)",
                        dataset_type="cmu-thailand-license-plates-v1",
                        split="valid",
                        metrics_row=ref_models[vrp_name]["metrics"],
                        source_rel="benchmarks/results/reference.json",
                    ),
                ],
            }
        )

    frontmatter = {
        "license": "agpl-3.0",
        "pipeline_tag": "object-detection",
        "library_name": "onnx",
        "base_model": "Ultralytics/YOLOv8",
        "base_model_relation": "finetune",
        "datasets": ["keremberke/license-plate-object-detection"],
        "metrics": ["map", "precision", "recall", "f1"],
        "tags": [
            "onnx",
            "onnxruntime",
            "yolov8",
            "object-detection",
            "license-plate-detection",
            "thai-license-plates",
            "thailand",
            "int8",
            "fp32",
            "cpu",
        ],
        "model-index": model_index,
    }
    dumped = yaml.safe_dump(
        frontmatter,
        sort_keys=False,
        allow_unicode=False,
        width=120,
    )
    return f"---\n{dumped}---\n"


def build_blocks(reports: dict[str, Any]) -> dict[str, str]:
    return {
        "unified-models-github": build_unified_table(reports, "github"),
        "unified-models-hf": build_unified_table(reports, "hf"),
        "unified-models-docs": build_unified_table(reports, "docs"),
        "vrp-test-hf": build_vrp_test_table(reports, "hf"),
        "vrp-test-docs": build_vrp_test_table(reports, "docs"),
        "vrp-by-size": build_vrp_by_size_table(reports),
        "cmu-accuracy": build_cmu_accuracy_table(reports),
        "cmu-threshold-sweep": build_cmu_threshold_sweep_table(reports),
        "cmu-vrp-zeroshot": build_cmu_external_table(reports, "vrp"),
        "au-full": build_cmu_external_table(reports, "au", "all"),
        "au-under-half": build_cmu_external_table(reports, "au", "under_half"),
        "au-half-or-more": build_cmu_external_table(reports, "au", "half_or_more"),
        "au-sensitivity": build_au_sensitivity_table(reports),
        "yolov9-comparison": build_yolov9_comparison_table(reports),
        "yolov9-transfer": build_yolov9_transfer_table(reports),
        "negative-scenes": build_negative_scenes_table(reports),
        "vrp-reference": vrp_comparison(reports),
        "vrp-reference-counts": vrp_comparison(reports, counts=True),
        "reference-cmu-52": build_reference_cmu_table(reports),
    }


def _check_balanced_markers(text: str, rel_path: str) -> None:
    stack: list[str] = []
    for match in ANY_MARKER_RE.finditer(text):
        kind, block_id = match.group(1), match.group(2)
        if kind == "BEGIN":
            if stack:
                raise ValueError(
                    f"{rel_path}: nested GENERATED marker {block_id!r} inside {stack[-1]!r}"
                )
            stack.append(block_id)
        else:
            if not stack or stack[-1] != block_id:
                raise ValueError(f"{rel_path}: unmatched END GENERATED marker {block_id!r}")
            stack.pop()
    if stack:
        raise ValueError(f"{rel_path}: unclosed BEGIN GENERATED marker {stack[-1]!r}")


def replace_generated_blocks(text: str, blocks: dict[str, str], rel_path: str) -> str:
    _check_balanced_markers(text, rel_path)
    seen: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        begin_tag, block_id, _, end_tag = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4),
        )
        if block_id not in blocks:
            raise ValueError(f"{rel_path}: unknown generated block id {block_id!r}")
        seen.append(block_id)
        return f"{begin_tag}{blocks[block_id]}{end_tag}"

    updated = MARKER_RE.sub(_sub, text)
    if not seen:
        raise ValueError(f"{rel_path}: expected at least one GENERATED block marker")
    return updated


def replace_frontmatter(text: str, frontmatter: str, rel_path: str) -> str:
    if not text.startswith("---\n"):
        raise ValueError(f"{rel_path}: expected YAML frontmatter starting with '---'")
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError(f"{rel_path}: missing closing YAML frontmatter delimiter '---'")
    body = text[end_idx + len("\n---\n") :]
    return frontmatter + body


def render_documents(
    root: Path,
    results_dir: Path,
    historical_dir: Path,
    *,
    skip_digest_check: bool = False,
) -> dict[str, tuple[str, str]]:
    reports = load_reports(results_dir, historical_dir)
    if not skip_digest_check:
        verify_report_digests(root, reports)
    blocks = build_blocks(reports)
    frontmatter = build_model_card_frontmatter(reports)

    rendered: dict[str, tuple[str, str]] = {}
    for rel in TARGET_DOCS:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing target Markdown file: {path}")
        original = path.read_text(encoding="utf-8")
        updated = original
        if rel == "docs/MODEL_CARD.md":
            updated = replace_frontmatter(updated, frontmatter, rel)
        updated = replace_generated_blocks(updated, blocks, rel)
        rendered[rel] = (original, updated)
    return rendered


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated documentation is up to date without modifying files.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing active benchmark JSON files (default: <root>/benchmarks/results).",
    )
    parser.add_argument(
        "--historical-dir",
        type=Path,
        default=None,
        help="Directory containing historical benchmark JSON files (default: <root>/benchmarks/historical).",
    )
    parser.add_argument(
        "--skip-digest-check",
        action="store_true",
        help="Skip cross-checking benchmark JSON SHA-256 digests against SHA256SUMS.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    results_dir = (args.results_dir or (root / "benchmarks" / "results")).resolve()
    historical_dir = (args.historical_dir or (root / "benchmarks" / "historical")).resolve()

    rendered = render_documents(
        root,
        results_dir,
        historical_dir,
        skip_digest_check=args.skip_digest_check,
    )

    out_of_sync: list[str] = []
    for rel, (original, updated) in rendered.items():
        if original == updated:
            continue
        out_of_sync.append(rel)
        if args.check:
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
            )
            diff_lines = list(diff)
            sys.stderr.writelines(diff_lines[:120])
            if len(diff_lines) > 120:
                sys.stderr.write(
                    f"... ({len(diff_lines) - 120} more diff lines truncated for {rel})\n"
                )
        else:
            (root / rel).write_text(updated, encoding="utf-8")

    if args.check:
        if out_of_sync:
            sys.stderr.write(
                "Generated documentation is out of sync: "
                + ", ".join(out_of_sync)
                + "\nRun `python scripts/generate_docs.py` to regenerate.\n"
            )
            return 1
        print(f"OK: {len(rendered)} generated documents are up to date.")
        return 0

    if out_of_sync:
        print("Updated: " + ", ".join(out_of_sync))
    else:
        print(f"No changes needed ({len(rendered)} documents already up to date).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
