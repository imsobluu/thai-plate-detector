"""Evaluation, benchmarking, leakage audit, and SVG plotting suite."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
RESULTS_DIR = BENCHMARKS_DIR / "results"
HISTORICAL_DIR = BENCHMARKS_DIR / "historical"

__all__ = ["BENCHMARKS_DIR", "HISTORICAL_DIR", "RESULTS_DIR", "ROOT"]
