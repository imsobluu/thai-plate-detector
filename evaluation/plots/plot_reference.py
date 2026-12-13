"""Draw the CMU comparison using a logarithmic time axis."""

import argparse
import json
import math
from pathlib import Path

from evaluation import RESULTS_DIR, ROOT


def render(models):
    def x(t):
        return 172 + 522 * (math.log10(t) - 1) / 3

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="930" height="526" viewBox="0 0 930 526" role="img" aria-labelledby="title desc">',
        '<title id="title">CMU validation latency by detector</title>',
        '<desc id="desc">Mean and 95th percentile time in milliseconds per image on a logarithmic axis. Exact values are in the accompanying table.</desc>',
        '<rect width="930" height="526" fill="#fff"/>',
        '<g font-family="Arial,sans-serif" font-size="14" fill="#1b303e">',
        '<text x="20" y="31" font-weight="bold" font-size="19">CMU validation · CPU latency per image</text>',
        '<text x="20" y="56">52 images · 0.5 vCPU · 512 MiB · logarithmic scale (ms)</text>',
        '<text x="20" y="91" font-weight="bold">Detector</text>',
        '<text x="805" y="91" text-anchor="end" font-weight="bold">Mean</text>',
        '<text x="905" y="91" text-anchor="end" font-weight="bold">p95</text>',
    ]
    for tick in (10, 30, 100, 300, 1000, 3000, 10000):
        pos = x(tick)
        svg.append(f'<path d="M{pos:.1f} 102V478" stroke="#dce4ea"/>')
        svg.append(f'<text x="{pos:.1f}" y="91" text-anchor="middle">{tick:,}</text>')
    for i, (key, row) in enumerate(
        sorted(models.items(), key=lambda item: item[1]["mean_ms"])
    ):
        y = 119 + i * 29
        a, b = row["mean_ms"], row["p95_ms"]
        label = "RT-DETRv2 FP32" if key == "rtdetr" else key.upper().replace("-", " ")
        svg.extend(
            [
                f'<text x="20" y="{y + 5}">{label}</text>',
                f'<path d="M{x(a):.1f} {y}H{x(b):.1f}" stroke="#8099af" stroke-width="2"/>',
                f'<circle cx="{x(a):.1f}" cy="{y}" r="5" fill="#006885"/>',
                f'<rect x="{x(b) - 4:.1f}" y="{y - 4}" width="8" height="8" fill="#ac4f17"/>',
                f'<text x="805" y="{y + 5}" text-anchor="end">{a:,.1f}</text>',
                f'<text x="905" y="{y + 5}" text-anchor="end">{b:,.1f}</text>',
            ]
        )
    svg.append(
        '<circle cx="177" cy="503" r="5" fill="#006885"/><text x="190" y="508">Mean</text><rect x="264" y="499" width="8" height="8" fill="#ac4f17"/><text x="281" y="508">95th percentile</text></g></svg>'
    )
    return "\n".join(svg) + "\n"


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=RESULTS_DIR / "reference.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/reference.svg",
    )
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text())
    args.output.write_text(render(data["models"]))


if __name__ == "__main__":
    main()
