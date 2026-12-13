"""Unified evaluation, benchmarking, and plotting CLI (`python -m evaluation`)."""

import importlib
import sys

COMMANDS = {
    "benchmark": (
        "evaluation.benchmark",
        "Measure CPU latency and match boxes on a CMU YOLOv8 archive",
    ),
    "accuracy": (
        "evaluation.accuracy",
        "Evaluate the four CMU exports on a CMU v1 YOLOv8 archive",
    ),
    "audit": (
        "evaluation.audit",
        "Run dataset geometry and exact/near-duplicate split-leakage audit",
    ),
    "external": (
        "evaluation.external",
        "Run external dataset evaluation (VRP, AU, CMU) with CIs and size AP",
    ),
    "sensitivity": (
        "evaluation.sensitivity",
        "Re-score exploratory AU vehicle subset excluding CMU source stems",
    ),
    "vrp-reference": (
        "evaluation.vrp_reference",
        "Collect predictions from a capped VRP test worker",
    ),
    "summarize-vrp-reference": (
        "evaluation.summarize_vrp_reference",
        "Pool VRP worker predictions and compute COCO metrics",
    ),
    "vrp-eval": (
        "evaluation.vrp_eval",
        "Evaluate all eight VRP exports on a single-class COCO ZIP",
    ),
    "vrp-curves": (
        "evaluation.vrp_curves",
        "Compute IoU >= 0.50 PR curves and score-cutoff sweeps for VRP exports",
    ),
    "compare": (
        "evaluation.compare",
        "Container worker for two-pass CMU comparison and negative controls",
    ),
    "summarize-comparison": (
        "evaluation.summarize_comparison",
        "Pool two independent container comparison passes into one report",
    ),
    "transfer": (
        "evaluation.transfer",
        "Container worker for VRP transfer comparison",
    ),
    "compare-reference": (
        "evaluation.compare_reference",
        "Container worker for 12-export + RT-DETRv2 CMU validation benchmark",
    ),
    "summarize-reference": (
        "evaluation.summarize_reference",
        "Validate and pool per-container reference benchmark reports",
    ),
    "plot-comparison": (
        "evaluation.plots.plot_comparison",
        "Render docs/comparison.svg and docs/recall.svg from historical reports",
    ),
    "plot-reference": (
        "evaluation.plots.plot_reference",
        "Render docs/reference.svg from benchmarks/results/reference.json",
    ),
    "plot-vrp": (
        "evaluation.plots.plot_vrp_charts",
        "Render docs/vrp-pr.svg and docs/overview.svg from public reports",
    ),
}


def format_help():
    width = max(len(name) for name in COMMANDS) + 2
    lines = [
        "usage: python -m evaluation <command> [args ...]",
        "",
        "Unified evaluation, benchmarking, and figure generation CLI.",
        "",
        "commands:",
    ]
    for name, (_, desc) in COMMANDS.items():
        lines.append(f"  {name:<{width}}{desc}")
    lines.extend(
        [
            "",
            "Run `python -m evaluation <command> --help` for subcommand options.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write(format_help())
        return 2
    cmd, rest = args[0], args[1:]
    if cmd in ("-h", "--help"):
        sys.stdout.write(format_help())
        return 0
    if cmd not in COMMANDS:
        valid = ", ".join(COMMANDS)
        sys.stderr.write(
            f"python -m evaluation: unknown command '{cmd}'\nChoose from: {valid}\n"
        )
        return 2
    module_name, _ = COMMANDS[cmd]
    module = importlib.import_module(module_name)
    result = module.main(rest, prog=f"python -m evaluation {cmd}")
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
