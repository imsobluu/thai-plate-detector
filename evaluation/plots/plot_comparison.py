"""Rebuild the model comparison graphic from measured results, without images."""

import argparse
import json
from pathlib import Path

from evaluation import HISTORICAL_DIR, ROOT


def chart(models):
    rows = sorted(models.items(), key=lambda pair: pair[1]["pipeline_ms"]["mean"])
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 408" role="img" aria-labelledby="title desc">
    <title id="title">Plate detector performance on the CMU validation set</title>
    <desc id="desc">Six models ordered by mean full pipeline time. Bars show mean milliseconds, average precision and peak memory. Exact values are in the companion table.</desc>
    <rect width="880" height="408" rx="14" fill="#101e32"/>
    <g font-family="system-ui, sans-serif" font-size="14" fill="#f2f6fc">
    <text x="23" y="34" font-weight="700" font-size="19">Plate detection on a half CPU core</text>
    <text x="23" y="59" fill="#bccde0">Linux ARM64 · 512 MiB · batch 1 · 52 validation images for accuracy</text>"""
    ]

    def bar(x, y, value, limit, color, unit):
        length = round(132 * value / limit, 2)
        parts.append(
            f'<rect x="{x}" y="{y - 10}" width="132" height="9" rx="4" fill="#31435b"/>'
        )
        parts.append(
            f'<rect x="{x}" y="{y - 10}" width="{length}" height="9" rx="4" fill="{color}"/>'
        )
        parts.append(f'<text x="{x + 142}" y="{y}">{value:.1f}{unit}</text>')

    for x, title in [
        (23, "Export"),
        (190, "Mean time (ms)"),
        (418, "CMU mAP@50–95"),
        (646, "Peak RSS (MiB)"),
    ]:
        parts.append(
            f'<text x="{x}" y="99" fill="#b5c9de" font-weight="600">{title}</text>'
        )
    ms = max(m["pipeline_ms"]["mean"] for _, m in rows)
    mib = max(m["peak_rss_mib"] for _, m in rows)
    for i, (key, m) in enumerate(rows):
        size, precision = key.split("-")
        name = (
            f"YOLOv9-T {size}" if precision == "v9" else f"{size} {precision.upper()}"
        )
        y = 138 + 41 * i
        parts.append(f'<text x="23" y="{y}" font-weight="600">{name}</text>')
        bar(190, y, m["pipeline_ms"]["mean"], ms, "#63c9fa", "")
        bar(418, y, 100 * m["valid"]["map50_95"], 100, "#5edab3", "%")
        bar(646, y, m["peak_rss_mib"], mib, "#d2adff", "")
    parts.append(
        '<text x="23" y="384" fill="#bccde0">Time includes ZIP read through filtering. Each column starts at zero. Lower time and RAM are better.</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


def recall_chart(models, transfer):
    """Connect the recall estimates for each export across the two datasets."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 378" role="img" aria-labelledby="title desc">',
        '<title id="title">Detection recall across two datasets</title>',
        '<desc id="desc">Each row compares CMU validation recall with external test recall at a shared score cutoff of 0.05.</desc>',
        '<rect width="880" height="378" rx="14" fill="#101e32"/>',
        '<g font-family="system-ui, sans-serif" font-size="14" fill="#f2f6fc">',
        '<text x="23" y="34" font-size="19" font-weight="700">How many plates did each model find?</text>',
        '<text x="23" y="60" fill="#bccde0">Recall at score above 0.05 and IoU ≥ 0.50 · up to three boxes per image</text>',
        '<text x="23" y="98" fill="#b5c9de">Export</text>',
        '<text x="705" y="98" fill="#63c9fa">VRP</text><text x="791" y="98" fill="#5edab3">CMU</text>',
    ]
    for percent in range(0, 101, 20):
        x = 170 + 5 * percent
        parts.append(
            f'<text x="{x}" y="98" text-anchor="middle" fill="#bccde0">{percent}%</text><path d="M{x} 110v218" stroke="#31435b"/>'
        )
    for i, (key, m) in enumerate(models.items()):
        size, precision = key.split("-")
        name = (
            f"YOLOv9-T {size}" if precision == "v9" else f"{size} {precision.upper()}"
        )
        y = 130 + 37 * i
        a, b = transfer[key]["recall"], m["valid"]["recall"]
        x1, x2 = 170 + 500 * a, 170 + 500 * b
        parts.append(
            f'<text x="23" y="{y + 5}">{name}</text><path d="M{x1} {y} H{x2}" stroke="#8299ae" stroke-width="2"/>'
        )
        for x, score, color, label in [
            (x1, a, "#63c9fa", 705),
            (x2, b, "#5edab3", 791),
        ]:
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/><text x="{label}" y="{y + 5}" fill="{color}">{score:.1%}</text>'
            )
    parts.append(
        '<text x="23" y="358" fill="#bccde0">VRP test · 902 plates       CMU validation · 52 plates       Baseline training overlap is unknown.</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "--comparison",
        type=Path,
        default=HISTORICAL_DIR / "comparison.json",
    )
    parser.add_argument(
        "--transfer",
        type=Path,
        default=HISTORICAL_DIR / "transfer.json",
    )
    parser.add_argument(
        "--comparison-output",
        type=Path,
        default=ROOT / "docs/comparison.svg",
    )
    parser.add_argument(
        "--recall-output",
        type=Path,
        default=ROOT / "docs/recall.svg",
    )
    args = parser.parse_args(argv)
    report = json.loads(args.comparison.read_text())
    args.comparison_output.write_text(chart(report["models"]))
    transfer = json.loads(args.transfer.read_text())
    args.recall_output.write_text(recall_chart(report["models"], transfer))


if __name__ == "__main__":
    main()
