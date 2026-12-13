"""Render public VRP precision-recall and 12-export overview SVGs from JSON reports.

Reads only committed public benchmark JSON reports (``benchmarks/results/vrp-curves.json``,
``benchmarks/results/vrp-test.json``, ``benchmarks/results/external.json``) and shipped ONNX
file sizes under ``models/``. No dataset archives or inference runs are needed.
"""

import argparse
import html
import json
from pathlib import Path

from evaluation import RESULTS_DIR, ROOT

FONT_STACK = (
    "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
)

# Colorblind-safe Okabe-Ito-derived palette tuned for high contrast on #101e32.
SIZE_COLORS = {
    256: "#f5a623",  # amber
    320: "#56b4e9",  # sky blue
    480: "#2dd4a8",  # mint
    640: "#f472b6",  # rose
}

VRP_ORDER = (
    "vrp-256-int8",
    "vrp-256-fp32",
    "vrp-320-int8",
    "vrp-320-fp32",
    "vrp-480-int8",
    "vrp-480-fp32",
    "vrp-640-int8",
    "vrp-640-fp32",
)
CMU_ORDER = ("256-int8", "256-fp32", "320-int8", "320-fp32")
SWEEP_TICKS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75)
PR_MARKER_CUTOFFS = (0.05, 0.25, 0.5)


def _esc(text):
    return html.escape(str(text), quote=True)


def _polyline_points(coords):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)


def _marker_svg(kind, cx, cy, color, *, filled=True, size=4.6):
    stroke = color
    fill = color if filled else "#101e32"
    sw = "1.8"
    if kind == "circle":
        return (
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
    if kind == "diamond":
        d = size + 1.0
        pts = (
            f"{cx:.2f},{cy - d:.2f} {cx + d:.2f},{cy:.2f} "
            f"{cx:.2f},{cy + d:.2f} {cx - d:.2f},{cy:.2f}"
        )
        return (
            f'<polygon points="{pts}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )
    if kind == "square":
        s = size * 0.9
        return (
            f'<rect x="{cx - s:.2f}" y="{cy - s:.2f}" '
            f'width="{2 * s:.2f}" height="{2 * s:.2f}" rx="1.2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
    raise ValueError(f"Unknown marker kind: {kind}")


def render_vrp_pr(curves_report):
    """Render ``docs/vrp-pr.svg`` from ``benchmarks/results/vrp-curves.json``."""
    models = curves_report["models"]
    dataset = curves_report["dataset"]
    n_images = int(dataset["images"])
    n_plates = int(dataset["plates"])

    width, height = 980, 590

    # Panel A: Zoomed operating corner PR curve (Recall 90..100%, Precision 80..100%)
    ax0, ay0, aw, ah = 74.0, 128.0, 444.0, 324.0
    r_min, r_max = 0.90, 1.00
    p_min, p_max = 0.80, 1.00

    def map_ax(r):
        return ax0 + (r - r_min) / (r_max - r_min) * aw

    def map_ay(p):
        return ay0 + (p_max - p) / (p_max - p_min) * ah

    # Inset inside Panel A lower-left empty region: Full 0..100% PR overview
    ix0, iy0, iw, ih = 94.0, 326.0, 134.0, 106.0

    def map_ix(r):
        return ix0 + r * iw

    def map_iy(p):
        return iy0 + (1.0 - p) * ih

    # Panel B: Stacked Precision (top) & Recall (bottom) across fixed cutoffs (CLI top-3)
    bx0, bw = 602.0, 344.0
    b1_y0, b1_h = 128.0, 144.0  # Precision 84..100%
    b2_y0, b2_h = 308.0, 144.0  # Recall 74..100%
    bp_min, bp_max = 0.84, 1.00
    br_min, br_max = 0.74, 1.00

    def map_bx(idx):
        return bx0 + 18.0 + idx * ((bw - 36.0) / (len(SWEEP_TICKS) - 1))

    def map_b1y(p):
        return b1_y0 + (bp_max - p) / (bp_max - bp_min) * b1_h

    def map_b2y(r):
        return b2_y0 + (br_max - r) / (br_max - br_min) * b2_h

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'role="img" aria-labelledby="title desc">'
        ),
        "<title id=\"title\">VRP test precision-recall curves and fixed score-cutoff sweep</title>",
        (
            "<desc id=\"desc\">Precision-recall curves at IoU 0.50 and fixed score-cutoff "
            f"precision and recall sweeps across all eight VRP YOLOv8n exports on {n_images} "
            f"test images ({n_plates} plates). Panel A zooms into 90 to 100 percent recall and "
            "80 to 100 percent precision with a full 0 to 100 percent inset. Panel B shows "
            "CLI top-3 precision and recall across fixed cutoffs from 0.01 to 0.75 without test tuning.</desc>"
        ),
        "<defs>",
        f'<clipPath id="pr-zoom-clip"><rect x="{ax0:.1f}" y="{ay0:.1f}" width="{aw:.1f}" height="{ah:.1f}"/></clipPath>',
        f'<clipPath id="pr-inset-clip"><rect x="{ix0:.1f}" y="{iy0:.1f}" width="{iw:.1f}" height="{ih:.1f}"/></clipPath>',
        f'<clipPath id="sweep-p-clip"><rect x="{bx0:.1f}" y="{b1_y0:.1f}" width="{bw:.1f}" height="{b1_h:.1f}"/></clipPath>',
        f'<clipPath id="sweep-r-clip"><rect x="{bx0:.1f}" y="{b2_y0:.1f}" width="{bw:.1f}" height="{b2_h:.1f}"/></clipPath>',
        "</defs>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#101e32"/>',
        f'<g font-family="{_esc(FONT_STACK)}" fill="#f2f6fc" style="font-variant-numeric:tabular-nums">',
        # Header
        '<text x="24" y="36" font-size="20" font-weight="700">VRP test precision-recall curves &amp; fixed score cutoffs</text>',
        (
            f'<text x="24" y="60" font-size="13" fill="#b8cae0">'
            f"8 VRP YOLOv8n exports · {n_images} test images · {n_plates} plates · "
            "IoU ≥ 0.50 · NMS 0.45 · fixed cutoffs only (no test tuning)</text>"
        ),
        # Panel headers
        '<text x="74" y="96" font-size="14" font-weight="700" fill="#e6effa">A. Precision-recall operating corner</text>',
        '<text x="74" y="114" font-size="11.5" fill="#9fb5cf">Max 100 boxes/image (COCO AP50 pool) · markers on INT8 curves</text>',
        '<text x="602" y="96" font-size="14" font-weight="700" fill="#e6effa">B. Fixed score-cutoff sweep (CLI top 3)</text>',
        '<text x="602" y="114" font-size="11.5" fill="#9fb5cf">Strict score &gt; cutoff · exact 0.05 parity with vrp-test.json</text>',
        # Panel A background & grid
        f'<rect x="{ax0:.1f}" y="{ay0:.1f}" width="{aw:.1f}" height="{ah:.1f}" rx="6" fill="#0b1524" stroke="#2a3d57" stroke-width="1"/>',
    ]

    # Panel A grid lines & axis ticks
    for pct in (90, 92, 94, 96, 98, 100):
        x = map_ax(pct / 100.0)
        parts.append(
            f'<line x1="{x:.2f}" y1="{ay0:.1f}" x2="{x:.2f}" y2="{ay0 + ah:.1f}" '
            'stroke="#1d2f47" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{ay0 + ah + 19:.1f}" text-anchor="middle" '
            f'font-size="11.5" fill="#b8cae0">{pct}%</text>'
        )
    for pct in (80, 85, 90, 95, 100):
        y = map_ay(pct / 100.0)
        parts.append(
            f'<line x1="{ax0:.1f}" y1="{y:.2f}" x2="{ax0 + aw:.1f}" y2="{y:.2f}" '
            'stroke="#1d2f47" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ax0 - 10:.1f}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11.5" fill="#b8cae0">{pct}%</text>'
        )

    # Subtle iso-F1 reference contours inside Panel A
    parts.append('<g clip-path="url(#pr-zoom-clip)">')
    for f1_val in (0.94, 0.96, 0.98):
        iso_pts = []
        for step in range(101):
            r = r_min + (r_max - r_min) * (step / 100.0)
            denom = 2.0 * r - f1_val
            if denom > 1e-6:
                p = (f1_val * r) / denom
                if p_min - 0.02 <= p <= p_max + 0.02:
                    iso_pts.append((map_ax(r), map_ay(p)))
        if len(iso_pts) >= 2:
            parts.append(
                f'<polyline points="{_polyline_points(iso_pts)}" fill="none" '
                'stroke="#233752" stroke-width="1" stroke-dasharray="3 4"/>'
            )
            _rx_end, ry_end = iso_pts[-1]
            parts.append(
                f'<text x="{ax0 + aw - 6:.2f}" y="{max(ay0 + 14, min(ay0 + ah - 6, ry_end - 4)):.2f}" '
                f'text-anchor="end" font-size="10" fill="#6d89ab">F1 {round(f1_val * 100)}%</text>'
            )

    # Draw FP32 curves first (dashed), then INT8 curves (solid) so INT8 stays crisp on top
    for precision in ("fp32", "int8"):
        for size in (256, 320, 480, 640):
            key = f"vrp-{size}-{precision}"
            m = models[key]
            color = SIZE_COLORS[size]
            pts = [
                (map_ax(pt["recall"]), map_ay(pt["precision"]))
                for pt in m["pr_curve"]
                if pt["recall"] >= r_min - 0.02
            ]
            # Prepend entry point at left edge if curve starts before r_min
            before = [pt for pt in m["pr_curve"] if pt["recall"] < r_min]
            if before:
                last_b = before[-1]
                pts.insert(0, (map_ax(last_b["recall"]), map_ay(last_b["precision"])))
            if precision == "fp32":
                parts.append(
                    f'<polyline points="{_polyline_points(pts)}" fill="none" '
                    f'stroke="{color}" stroke-width="1.8" stroke-dasharray="5 3.5" '
                    'stroke-opacity="0.88" stroke-linecap="round" stroke-linejoin="round"/>'
                )
            else:
                parts.append(
                    f'<polyline points="{_polyline_points(pts)}" fill="none" '
                    f'stroke="{color}" stroke-width="2.4" '
                    'stroke-linecap="round" stroke-linejoin="round"/>'
                )

    # Fixed-cutoff markers on INT8 curves (using exact top100 point lying directly on PR curve)
    marker_map = {0.05: "circle", 0.25: "diamond", 0.5: "square"}
    for size in (256, 320, 480, 640):
        key = f"vrp-{size}-int8"
        m = models[key]
        color = SIZE_COLORS[size]
        for cut in PR_MARKER_CUTOFFS:
            sw_row = next(s for s in m["sweep"] if abs(s["threshold"] - cut) < 1e-12)
            t100 = sw_row["top100"]
            mx, my = map_ax(t100["recall"]), map_ay(t100["precision"])
            parts.append(
                _marker_svg(marker_map[cut], mx, my, color, filled=True, size=4.2)
            )
    parts.append("</g>")

    # Panel A axis labels
    parts.append(
        f'<text x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 38:.1f}" text-anchor="middle" '
        'font-size="12" font-weight="600" fill="#cbd8e8">Recall at IoU ≥ 0.50</text>'
    )
    parts.append(
        f'<text x="24" y="{ay0 + ah / 2:.1f}" text-anchor="middle" font-size="12" '
        f'font-weight="600" fill="#cbd8e8" transform="rotate(-90 24 {ay0 + ah / 2:.1f})">Precision</text>'
    )

    # Full 0..100% PR inset in lower-left empty corner of Panel A
    parts.append(
        f'<rect x="{ix0 - 12:.1f}" y="{iy0 - 20:.1f}" width="{iw + 22:.1f}" height="{ih + 34:.1f}" '
        'rx="6" fill="#101e32" fill-opacity="0.95" stroke="#314766" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{ix0:.1f}" y="{iy0 - 6:.1f}" font-size="10.5" font-weight="600" fill="#cbd8e8">Full PR (0–100%)</text>'
    )
    parts.append(
        f'<rect x="{ix0:.1f}" y="{iy0:.1f}" width="{iw:.1f}" height="{ih:.1f}" fill="#08101c" stroke="#2a3d57" stroke-width="0.9"/>'
    )
    # Inset zoomed-region box highlight
    zx0, zy0 = map_ix(r_min), map_iy(p_max)
    zw, zh = map_ix(r_max) - zx0, map_iy(p_min) - zy0
    parts.append(
        f'<rect x="{zx0:.2f}" y="{zy0:.2f}" width="{zw:.2f}" height="{zh:.2f}" '
        'fill="#56b4e9" fill-opacity="0.16" stroke="#93c5fd" stroke-width="1"/>'
    )
    parts.append('<g clip-path="url(#pr-inset-clip)">')
    for size in (256, 320, 480, 640):
        m = models[f"vrp-{size}-int8"]
        pts = [
            (map_ix(pt["recall"]), map_iy(pt["precision"])) for pt in m["pr_curve"]
        ]
        parts.append(
            f'<polyline points="{_polyline_points(pts)}" fill="none" '
            f'stroke="{SIZE_COLORS[size]}" stroke-width="1.35"/>'
        )
    parts.append("</g>")
    parts.append(
        f'<text x="{ix0:.1f}" y="{iy0 + ih + 10:.1f}" font-size="9.5" fill="#9fb5cf">0%</text>'
    )
    parts.append(
        f'<text x="{ix0 + iw:.1f}" y="{iy0 + ih + 10:.1f}" text-anchor="end" font-size="9.5" fill="#9fb5cf">100% R</text>'
    )

    # Panel B1 (Precision vs cutoff) & Panel B2 (Recall vs cutoff)
    b_panels = [
        (b1_y0, b1_h, "Precision (CLI top 3)", (85, 90, 95, 100), map_b1y),
        (b2_y0, b2_h, "Recall (CLI top 3)", (75, 80, 85, 90, 95, 100), map_b2y),
    ]
    for y0, h, _title, ticks, ymap in b_panels:
        parts.append(
            f'<rect x="{bx0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{h:.1f}" '
            'rx="6" fill="#0b1524" stroke="#2a3d57" stroke-width="1"/>'
        )
        for pct in ticks:
            yy = ymap(pct / 100.0)
            parts.append(
                f'<line x1="{bx0:.1f}" y1="{yy:.2f}" x2="{bx0 + bw:.1f}" y2="{yy:.2f}" '
                'stroke="#1d2f47" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{bx0 - 8:.1f}" y="{yy + 4:.2f}" text-anchor="end" '
                f'font-size="11" fill="#b8cae0">{pct}%</text>'
            )

    # Vertical grid lines for fixed cutoffs & highlighted 0.05 CLI default line
    default_x = map_bx(SWEEP_TICKS.index(0.05))
    for idx, cut in enumerate(SWEEP_TICKS):
        x = map_bx(idx)
        is_def = abs(cut - 0.05) < 1e-12
        stroke = "#47668a" if is_def else "#1d2f47"
        dash = ' stroke-dasharray="4 3"' if is_def else ""
        parts.append(
            f'<line x1="{x:.2f}" y1="{b1_y0:.1f}" x2="{x:.2f}" y2="{b1_y0 + b1_h:.1f}" '
            f'stroke="{stroke}" stroke-width="1.2"{dash}/>'
        )
        parts.append(
            f'<line x1="{x:.2f}" y1="{b2_y0:.1f}" x2="{x:.2f}" y2="{b2_y0 + b2_h:.1f}" '
            f'stroke="{stroke}" stroke-width="1.2"{dash}/>'
        )
        lbl = f"{cut:.2f}"
        fill = "#f2f6fc" if is_def else "#b8cae0"
        weight = "700" if is_def else "400"
        parts.append(
            f'<text x="{x:.2f}" y="{b2_y0 + b2_h + 19:.1f}" text-anchor="middle" '
            f'font-size="11.5" font-weight="{weight}" fill="{fill}">{lbl}</text>'
        )
    for y0, h, title, _ticks, _ymap in b_panels:
        is_prec = "Precision" in title
        tag_w = 132.0 if is_prec else 112.0
        tag_x = (bx0 + bw - tag_w - 8.0) if is_prec else (bx0 + 8.0)
        tag_y = y0 + h - 24.0
        parts.append(
            f'<rect x="{tag_x:.1f}" y="{tag_y:.1f}" width="{tag_w:.1f}" height="18" rx="4" '
            'fill="#0b1524" fill-opacity="0.92"/>'
        )
        parts.append(
            f'<text x="{tag_x + tag_w / 2:.1f}" y="{tag_y + 12.5:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="#b8cae0">{_esc(title)}</text>'
        )
    parts.append(
        f'<rect x="{default_x - 54:.2f}" y="{b1_y0 + b1_h + 7:.1f}" width="108" height="19" rx="9.5" '
        'fill="#162d4a" stroke="#47668a" stroke-width="0.9"/>'
    )
    parts.append(
        f'<text x="{default_x:.2f}" y="{b1_y0 + b1_h + 20:.1f}" text-anchor="middle" '
        'font-size="10.5" font-weight="600" fill="#93c5fd">0.05 CLI default</text>'
    )
    parts.append(
        f'<text x="{bx0 + bw / 2:.1f}" y="{b2_y0 + b2_h + 38:.1f}" text-anchor="middle" '
        'font-size="12" font-weight="600" fill="#cbd8e8">Fixed score cutoff (score &gt; threshold, discrete steps)</text>'
    )

    # Plot Panel B1 (Precision) & B2 (Recall) series for all 8 models
    for clip_id, metric, ymap in [
        ("sweep-p-clip", "precision", map_b1y),
        ("sweep-r-clip", "recall", map_b2y),
    ]:
        parts.append(f'<g clip-path="url(#{clip_id})">')
        for precision in ("fp32", "int8"):
            for size in (256, 320, 480, 640):
                m = models[f"vrp-{size}-{precision}"]
                color = SIZE_COLORS[size]
                coords = []
                for idx, cut in enumerate(SWEEP_TICKS):
                    row = next(s for s in m["sweep"] if abs(s["threshold"] - cut) < 1e-12)
                    coords.append((map_bx(idx), ymap(row[metric])))
                if precision == "fp32":
                    parts.append(
                        f'<polyline points="{_polyline_points(coords)}" fill="none" '
                        f'stroke="{color}" stroke-width="1.6" stroke-dasharray="4.5 3" '
                        'stroke-opacity="0.85"/>'
                    )
                else:
                    parts.append(
                        f'<polyline points="{_polyline_points(coords)}" fill="none" '
                        f'stroke="{color}" stroke-width="2.2"/>'
                    )
                    for cx, cy in coords:
                        parts.append(
                            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.8" fill="{color}"/>'
                        )
        parts.append("</g>")

    # Bottom Legend Bar (clean card strip)
    ly = 508.0
    parts.append(
        f'<rect x="24" y="{ly:.1f}" width="{width - 48}" height="44" rx="8" '
        'fill="#16273f" stroke="#2a3d57" stroke-width="1"/>'
    )
    # 4 Resolution legend items with exact AP50
    lx_positions = (40, 200, 360, 520)
    for lx, size in zip(lx_positions, (256, 320, 480, 640)):
        ap_i = 100.0 * models[f"vrp-{size}-int8"]["ap50_101"]
        ap_f = 100.0 * models[f"vrp-{size}-fp32"]["ap50_101"]
        color = SIZE_COLORS[size]
        parts.append(
            f'<line x1="{lx}" y1="{ly + 22:.1f}" x2="{lx + 20}" y2="{ly + 22:.1f}" '
            f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
        )
        parts.append(
            f'<text x="{lx + 27}" y="{ly + 19:.1f}" font-size="12" font-weight="700" fill="#f2f6fc">VRP {size}</text>'
        )
        parts.append(
            f'<text x="{lx + 27}" y="{ly + 34:.1f}" font-size="10.5" fill="#b8cae0">AP50 {ap_i:.1f}% / {ap_f:.1f}%</text>'
        )

    # Line style & cutoff marker keys on the right of the legend strip
    parts.append(
        f'<line x1="680" y1="{ly + 10:.1f}" x2="680" y2="{ly + 34:.1f}" stroke="#314766" stroke-width="1"/>'
    )
    # INT8 / FP32 line style key
    parts.append(
        f'<line x1="696" y1="{ly + 15:.1f}" x2="718" y2="{ly + 15:.1f}" stroke="#cbd8e8" stroke-width="2.4"/>'
    )
    parts.append(
        f'<text x="724" y="{ly + 19:.1f}" font-size="11.5" fill="#e6effa">INT8</text>'
    )
    parts.append(
        f'<line x1="696" y1="{ly + 31:.1f}" x2="718" y2="{ly + 31:.1f}" stroke="#cbd8e8" stroke-width="1.8" stroke-dasharray="4.5 3"/>'
    )
    parts.append(
        f'<text x="724" y="{ly + 35:.1f}" font-size="11.5" fill="#b8cae0">FP32</text>'
    )

    # Cutoff marker key (Panel A)
    parts.append(
        f'<line x1="772" y1="{ly + 10:.1f}" x2="772" y2="{ly + 34:.1f}" stroke="#314766" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="786" y="{ly + 17:.1f}" font-size="10.5" font-weight="600" fill="#9fb5cf">Panel A cutoffs (INT8):</text>'
    )
    for mx, kind, label in [
        (792, "circle", ">0.05"),
        (848, "diamond", ">0.25"),
        (904, "square", ">0.50"),
    ]:
        parts.append(_marker_svg(kind, mx, ly + 31.0, "#cbd8e8", filled=True, size=3.8))
        parts.append(
            f'<text x="{mx + 9}" y="{ly + 35:.1f}" font-size="11" fill="#e6effa">{_esc(label)}</text>'
        )

    # Footer
    parts.append(
        f'<text x="24" y="{height - 14}" font-size="11" fill="#9fb5cf">'
        "Legend lists INT8 / FP32 COCO AP50. Descriptive test results at fixed cutoffs only; "
        "select operating thresholds on validation or target footage.</text>"
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def collect_model_sizes_mib(root=ROOT):
    """Read exact ONNX file sizes in MiB for all 12 shipped exports."""
    sizes = {}
    for key in VRP_ORDER:
        sizes[key] = (Path(root) / "models" / f"{key}.onnx").stat().st_size / (1024**2)
    for key in CMU_ORDER:
        sizes[f"cmu-{key}"] = (
            Path(root) / "models" / f"plate-{key}.onnx"
        ).stat().st_size / (1024**2)
    return sizes


def render_overview(vrp_test, external, model_sizes_mib):
    """Render ``docs/overview.svg`` covering all 12 exports on public VRP test."""
    ext_models = external["models"]
    cmu_val_aps = [100.0 * ext_models[k]["cmu"]["valid"]["map50_95"] for k in CMU_ORDER]
    cmu_val_lo, cmu_val_hi = min(cmu_val_aps), max(cmu_val_aps)

    width, height = 980, 694
    max_mib = 12.0

    # Column geometry
    col_export_x = 24.0
    col_size = (182.0, 82.0, 272.0)     # bar_x, bar_w, text_x
    col_ap = (332.0, 96.0, 436.0)       # VRP AP50-95
    col_ap50 = (496.0, 96.0, 600.0)     # VRP AP50
    col_small = (660.0, 96.0, 764.0)    # Small AP50-95
    col_f1 = (824.0, 84.0, 916.0)       # F1 @ >0.05

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'role="img" aria-labelledby="title desc">'
        ),
        "<title id=\"title\">All 12 shipped exports on public VRP test accuracy and model size</title>",
        (
            "<desc id=\"desc\">Comparable public Vehicle Registration Plates test accuracy "
            "(882 images, 902 plates) and ONNX file size across all 12 shipped exports. "
            "The eight VRP exports are evaluated in-domain; the four CMU exports are evaluated "
            "out-of-domain (zero-shot) on VRP test.</desc>"
        ),
        f'<rect width="{width}" height="{height}" rx="14" fill="#101e32"/>',
        f'<g font-family="{_esc(FONT_STACK)}" fill="#f2f6fc" style="font-variant-numeric:tabular-nums">',
        # Title & subtitle
        '<text x="24" y="36" font-size="20" font-weight="700">All 12 shipped ONNX exports on public VRP test</text>',
        (
            '<text x="24" y="60" font-size="13" fill="#b8cae0">'
            "Shared public protocol: 882 VRP test images · 902 plates (151 small) · "
            "COCO AP (&gt;0, max 100) · F1 (&gt;0.05, top 3, IoU ≥ 0.50)</text>"
        ),
        # Column headers
        f'<line x1="24" y1="78" x2="{width - 24}" y2="78" stroke="#253852" stroke-width="1"/>',
        f'<text x="{col_export_x:.0f}" y="100" font-size="12" font-weight="700" fill="#cbd8e8">Export</text>',
        f'<text x="{col_size[0]:.0f}" y="100" font-size="12" font-weight="700" fill="#cbd8e8">Size (MiB)</text>',
        f'<text x="{col_ap[0]:.0f}" y="100" font-size="12" font-weight="700" fill="#2dd4a8">VRP AP50–95</text>',
        f'<text x="{col_ap50[0]:.0f}" y="100" font-size="12" font-weight="700" fill="#56b4e9">VRP AP50</text>',
        f'<text x="{col_small[0]:.0f}" y="100" font-size="12" font-weight="700" fill="#f5a623">Small AP50–95</text>',
        f'<text x="{col_f1[0]:.0f}" y="100" font-size="12" font-weight="700" fill="#c79bff">F1 (&gt;0.05)</text>',
        f'<line x1="24" y1="110" x2="{width - 24}" y2="110" stroke="#253852" stroke-width="1"/>',
    ]

    def add_section_banner(y, title, badge_text, badge_bg, badge_fg, note):
        parts.append(
            f'<rect x="24" y="{y:.1f}" width="{width - 48}" height="30" rx="6" fill="#16273f"/>'
        )
        parts.append(
            f'<text x="34" y="{y + 19.5:.1f}" font-size="12.5" font-weight="700" fill="#f2f6fc">{_esc(title)}</text>'
        )
        bx = 198.0
        bw = max(144.0, len(badge_text) * 7.2 + 22.0)
        parts.append(
            f'<rect x="{bx:.1f}" y="{y + 6:.1f}" width="{bw:.1f}" height="18" rx="9" fill="{badge_bg}"/>'
        )
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{y + 18.5:.1f}" text-anchor="middle" '
            f'font-size="10.5" font-weight="700" fill="{badge_fg}">{_esc(badge_text)}</text>'
        )
        parts.append(
            f'<text x="{bx + bw + 14:.1f}" y="{y + 19:.1f}" font-size="11.5" fill="#b8cae0">{_esc(note)}</text>'
        )

    def add_bar(col, y, value, limit, color, fmt):
        bx, bw, tx = col
        length = max(0.0, min(bw, bw * (value / limit)))
        rx = min(4.0, length / 2.0)
        parts.append(
            f'<rect x="{bx:.1f}" y="{y - 9:.1f}" width="{bw:.1f}" height="10" rx="4" fill="#23364f"/>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{y - 9:.1f}" width="{length:.2f}" height="10" rx="{rx:.2f}" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{y:.1f}" font-size="12" fill="#e6effa">{_esc(fmt(value))}</text>'
        )

    def add_row(y, label, precision, mib, metrics, *, shaded=False):
        if shaded:
            parts.append(
                f'<rect x="24" y="{y - 19:.1f}" width="{width - 48}" height="32" rx="5" fill="#13233a"/>'
            )
        parts.append(
            f'<text x="{col_export_x + 8:.0f}" y="{y:.1f}" font-size="13" font-weight="600" fill="#f2f6fc">{_esc(label)}</text>'
        )
        is_int8 = precision == "int8"
        pill_bg = "#133a4f" if is_int8 else "#2a3548"
        pill_fg = "#7dd3fc" if is_int8 else "#cbd5e1"
        parts.append(
            f'<rect x="112" y="{y - 12.5:.1f}" width="44" height="17" rx="8.5" fill="{pill_bg}"/>'
        )
        parts.append(
            f'<text x="134" y="{y - 0.5:.1f}" text-anchor="middle" font-size="10.5" '
            f'font-weight="700" fill="{pill_fg}">{precision.upper()}</text>'
        )

        size_color = "#7dd3fc" if is_int8 else "#94a3b8"
        add_bar(col_size, y, mib, max_mib, size_color, lambda v: f"{v:.2f}")
        add_bar(
            col_ap, y, 100.0 * metrics["map50_95"], 100.0, "#2dd4a8", lambda v: f"{v:.1f}%"
        )
        add_bar(
            col_ap50, y, 100.0 * metrics["map50"], 100.0, "#56b4e9", lambda v: f"{v:.1f}%"
        )
        add_bar(
            col_small,
            y,
            100.0 * metrics["coco_by_size"]["small"]["map50_95"],
            100.0,
            "#f5a623",
            lambda v: f"{v:.1f}%",
        )
        add_bar(
            col_f1, y, 100.0 * metrics["f1"], 100.0, "#c79bff", lambda v: f"{v:.1f}%"
        )

    # Section 1: VRP Family (8 exports, in-domain)
    add_section_banner(
        120.0,
        "VRP family (8 exports)",
        "IN-DOMAIN ON VRP TEST",
        "#123d35",
        "#5eead4",
        "Trained on VRP v1 (6,176 images) · evaluated on VRP test split",
    )
    for idx, key in enumerate(VRP_ORDER):
        _, size_s, precision = key.split("-")
        y = 176.0 + idx * 33.0
        add_row(
            y,
            f"VRP {size_s}",
            precision,
            model_sizes_mib[key],
            vrp_test[key],
            shaded=(idx // 2) % 2 == 1,
        )

    # Section 2: CMU Family (4 exports, out-of-domain zero-shot)
    add_section_banner(
        444.0,
        "CMU family (4 exports)",
        "OUT-OF-DOMAIN · ZERO-SHOT",
        "#3f2c14",
        "#fbbf24",
        f"Trained on CMU v1 (141 imgs, 0 small; CMU val AP50–95: {cmu_val_lo:.1f}–{cmu_val_hi:.1f}%)",
    )
    for idx, key in enumerate(CMU_ORDER):
        size_s, precision = key.split("-")
        y = 500.0 + idx * 33.0
        add_row(
            y,
            f"CMU {size_s}",
            precision,
            model_sizes_mib[f"cmu-{key}"],
            ext_models[key]["vrp"],
            shaded=(idx // 2) % 2 == 1,
        )

    # Footer notes
    parts.append(
        f'<line x1="24" y1="628" x2="{width - 24}" y2="628" stroke="#253852" stroke-width="1"/>'
    )
    parts.append(
        '<text x="24" y="650" font-size="11.5" fill="#cbd8e8">'
        "Sources: benchmarks/results/vrp-test.json (VRP) · benchmarks/results/external.json (CMU) · "
        "models/*.onnx file sizes (INT8 ~3.2 MiB vs FP32 ~11.6 MiB).</text>"
    )
    parts.append(
        '<text x="24" y="672" font-size="11" fill="#9fb5cf">'
        "All bars start at zero (Size 0–12 MiB; accuracy 0–100%). "
        "Small AP50–95 covers 151 plates under 32² px². Validate on target cameras before use.</text>"
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "--curves",
        type=Path,
        default=RESULTS_DIR / "vrp-curves.json",
    )
    parser.add_argument(
        "--vrp-test",
        type=Path,
        default=RESULTS_DIR / "vrp-test.json",
    )
    parser.add_argument(
        "--external",
        type=Path,
        default=RESULTS_DIR / "external.json",
    )
    parser.add_argument(
        "--pr-output",
        type=Path,
        default=ROOT / "docs/vrp-pr.svg",
    )
    parser.add_argument(
        "--overview-output",
        type=Path,
        default=ROOT / "docs/overview.svg",
    )
    args = parser.parse_args(argv)

    curves = json.loads(args.curves.read_text())
    vrp_test = json.loads(args.vrp_test.read_text())
    external = json.loads(args.external.read_text())
    sizes = collect_model_sizes_mib(ROOT)

    args.pr_output.write_text(render_vrp_pr(curves))
    args.overview_output.write_text(render_overview(vrp_test, external, sizes))


if __name__ == "__main__":
    main()
