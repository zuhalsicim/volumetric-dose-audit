# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Run dual-color light-sheet benchmark and render deterministic SVG + JSON artifacts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from volumetric_dose_audit.audit import (
    audit_float32_dose_accumulation,
    audit_stage_sync_jitter,
)
from volumetric_dose_audit.forward import (
    LightSheetConfig,
    LightSheetOperator,
    make_microfluidic_phantom,
)
from volumetric_dose_audit.inverse import (
    _objective_and_grad,
    evaluate_dose,
    optimize_adjoint_fista,
    solve_beer_lambert_baseline,
    solve_naive_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "benchmark_summary.json"
OUT_SVG = REPO_ROOT / "docs" / "volumetric_dose_comparison.svg"


def _verify_adjoint_and_grad(op: LightSheetOperator, target: NDArray[np.bool_]) -> dict[str, float]:
    """Check <F(P), R> == <P, F^T(R)> to machine precision and compare analytical vs FD grad."""
    rng = np.random.default_rng(123)
    p = rng.uniform(0.0, 2.0, size=(op.config.nz, op.config.nx))
    r = rng.standard_normal((op.config.nz, op.config.nx))
    lhs = float(np.sum(op.forward(p) * r))
    rhs = float(np.sum(p * op.adjoint(r)))
    adjoint_rel_err = abs(lhs - rhs) / max(abs(lhs), 1.0e-12)

    _, grad = _objective_and_grad(
        op, p, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
    )
    eps = 1.0e-6
    probe_indices = [(12, 15), (40, 40), (65, 68), (28, 60), (55, 22)]
    max_fd_err = 0.0
    for iz, ix in probe_indices:
        p_plus = p.copy()
        p_minus = p.copy()
        p_plus[iz, ix] += eps
        p_minus[iz, ix] -= eps
        l_plus, _ = _objective_and_grad(
            op, p_plus, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
        )
        l_minus, _ = _objective_and_grad(
            op, p_minus, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
        )
        fd = (l_plus - l_minus) / (2.0 * eps)
        err = abs(fd - float(grad[iz, ix])) / max(abs(fd), 1.0)
        max_fd_err = max(max_fd_err, err)

    return {
        "adjoint_inner_product_rel_err": float(f"{adjoint_rel_err:.3e}"),
        "finite_diff_grad_max_rel_err": float(f"{max_fd_err:.3e}"),
    }


def _render_panel_cells(
    mask_cured: NDArray[np.bool_],
    target: NDArray[np.bool_],
    x0: float,
    y0: float,
    size_px: float,
    stride: int = 2,
) -> list[str]:
    """Render downsampled 2D cross-section comparing cured voxels vs target geometry."""
    sub_c = mask_cured[::stride, ::stride]
    sub_t = target[::stride, ::stride]
    nz_s, nx_s = sub_c.shape
    cw = size_px / nx_s
    ch = size_px / nz_s
    out: list[str] = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{size_px:.1f}" height="{size_px:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    ]
    # Color code: true positive = deep blue, missed target = light slate, void overcure = crimson
    for iz in range(nz_s):
        for ix in range(nx_s):
            c_on = bool(sub_c[iz, ix])
            t_on = bool(sub_t[iz, ix])
            if c_on and t_on:
                fill = "#1d4ed8"
            elif t_on and not c_on:
                fill = "#cbd5e1"
            elif c_on and not t_on:
                fill = "#dc2626"
            else:
                continue
            rx = x0 + ix * cw
            ry = y0 + iz * ch
            out.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.25:.2f}" '
                f'height="{ch + 0.25:.2f}" fill="{fill}"/>'
            )
    return out


def render_comparison_svg(
    target: NDArray[np.bool_],
    doses: dict[str, NDArray[np.float64]],
    summary: dict[str, object],
) -> str:
    """Render a crisp two-row vector figure: cross-sections + sync-jitter and IoU curves."""
    w, h = 980, 520
    methods = summary["methods"]
    assert isinstance(methods, dict)
    jitter = summary["stage_sync_jitter"]
    assert isinstance(jitter, list)

    lines: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-label="Dual-color light-sheet dose benchmark">'
        ),
        "<style>",
        (
            "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', "
            "Helvetica, Arial, sans-serif; fill: #0f172a; }"
        ),
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .sub { font-size: 11.5px; fill: #475569; }",
        "  .panel { font-size: 12.5px; font-weight: 600; }",
        "  .lbl { font-size: 10.5px; fill: #334155; }",
        "  .val { font-size: 10.5px; font-weight: 600; }",
        "  .tick { font-size: 9.5px; fill: #64748b; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        (
            '<text x="24" y="28" class="title">'
            "Dual-Color Light-Sheet Inverse Dose Verification (8 mm x 8 mm Resin Vat)"
            "</text>"
        ),
        (
            '<text x="24" y="45" class="sub">'
            "Blue: cured solid | Gray: missed target | Red: void overcure (clogging)"
            "</text>"
        ),
    ]

    # Top row: 4 cross-sections (Target, Naive, Beer-Lambert, Adjoint FISTA)
    panels = [
        ("Target Phantom", target, None),
        ("1. Naive Center-Cal Slice", doses["naive"] >= 1.0, methods["naive"]),
        ("2. Beer-Lambert Gain", doses["beer_lambert"] >= 1.0, methods["beer_lambert"]),
        ("3. Adjoint FISTA", doses["adjoint_fista"] >= 1.0, methods["adjoint_fista"]),
    ]
    box_sz = 190.0
    gap = 46.0
    x_start = 34.0
    y_top = 74.0
    for idx, (title, mask, mdict) in enumerate(panels):
        px = x_start + idx * (box_sz + gap)
        cx = px + box_sz / 2.0
        lines.append(
            f'<text x="{cx:.1f}" y="{y_top - 8:.1f}" text-anchor="middle" '
            f'class="panel">{title}</text>'
        )
        lines.extend(_render_panel_cells(mask, target, px, y_top, box_sz, stride=2))
        if mdict is None:
            cap = "3 micro-channels + center pillar"
        else:
            ov_pct = float(mdict["void_overcure_rate"]) * 100.0
            cap = f"IoU {mdict['voxel_iou']:.3f} | Overcure {ov_pct:.1f}%"
        lines.append(
            f'<text x="{cx:.1f}" y="{y_top + box_sz + 16:.1f}" '
            f'text-anchor="middle" class="lbl">{cap}</text>'
        )

    # Bottom Left: Method metrics grouped bar chart (Overall IoU vs Far-Side IoU)
    bl_x0, bl_y0, bl_w, bl_h = 140.0, 326.0, 310.0, 145.0
    lines.append(
        '<text x="24" y="312" class="panel">'
        "A. Geometry Fidelity: Overall IoU vs Far-Side IoU"
        "</text>"
    )
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = bl_x0 + tick * bl_w
        lines.append(
            f'<line x1="{tx:.1f}" y1="{bl_y0 - 4:.1f}" x2="{tx:.1f}" '
            f'y2="{bl_y0 + bl_h:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="{bl_y0 + bl_h + 14:.1f}" '
            f'text-anchor="middle" class="tick">{tick:.2f}</text>'
        )

    bar_rows = [
        ("Naive Slice", methods["naive"]),
        ("Beer-Lambert", methods["beer_lambert"]),
        ("Adjoint FISTA", methods["adjoint_fista"]),
    ]
    for ridx, (rlabel, md) in enumerate(bar_rows):
        ry = bl_y0 + 10.0 + ridx * 46.0
        lines.append(
            f'<text x="{bl_x0 - 8:.1f}" y="{ry + 17:.1f}" text-anchor="end" '
            f'class="lbl">{rlabel}</text>'
        )
        w1 = max(2.0, float(md["voxel_iou"]) * bl_w)
        w2 = max(2.0, float(md["far_side_iou"]) * bl_w)
        lines.append(
            f'<rect x="{bl_x0:.1f}" y="{ry:.1f}" width="{w1:.1f}" '
            'height="13" fill="#1d4ed8" rx="2"/>'
        )
        lines.append(
            f'<text x="{bl_x0 + w1 + 5:.1f}" y="{ry + 10.5:.1f}" '
            f'class="tick">IoU {md["voxel_iou"]:.3f}</text>'
        )
        lines.append(
            f'<rect x="{bl_x0:.1f}" y="{ry + 16:.1f}" width="{w2:.1f}" '
            'height="13" fill="#0f766e" rx="2"/>'
        )
        lines.append(
            f'<text x="{bl_x0 + w2 + 5:.1f}" y="{ry + 26.5:.1f}" '
            f'class="tick">Far {md["far_side_iou"]:.3f}</text>'
        )

    # Bottom Right: Stage-Sync Jitter sensitivity curve for Adjoint FISTA
    br_x0, br_y0, br_w, br_h = 560.0, 326.0, 385.0, 145.0
    lines.append(
        '<text x="530" y="312" class="panel">'
        "B. Stage-Sync Jitter Audit (Adjoint FISTA IoU and Overcure)"
        "</text>"
    )
    lines.append(
        f'<rect x="{br_x0:.1f}" y="{br_y0:.1f}" width="{br_w:.1f}" '
        f'height="{br_h:.1f}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>'
    )
    for ytick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = br_y0 + br_h - ytick * br_h
        lines.append(
            f'<line x1="{br_x0:.1f}" y1="{yy:.1f}" x2="{br_x0 + br_w:.1f}" '
            f'y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{br_x0 - 6:.1f}" y="{yy + 3:.1f}" '
            f'text-anchor="end" class="tick">{ytick:.2f}</text>'
        )

    max_shift = max(float(pt["shift_um"]) for pt in jitter)
    iou_pts = []
    ov_pts = []
    for pt in jitter:
        sx = br_x0 + 18.0 + (float(pt["shift_um"]) / max(max_shift, 1.0)) * (br_w - 36.0)
        sy_iou = br_y0 + br_h - float(pt["voxel_iou"]) * br_h
        sy_ov = br_y0 + br_h - float(pt["void_overcure_rate"]) * br_h
        iou_pts.append((sx, sy_iou, float(pt["shift_um"])))
        ov_pts.append((sx, sy_ov))
        lines.append(
            f'<text x="{sx:.1f}" y="{br_y0 + br_h + 14:.1f}" '
            f'text-anchor="middle" class="tick">{int(pt["shift_um"])} um</text>'
        )

    lines.append(
        '<polyline fill="none" stroke="#1d4ed8" stroke-width="2.2" points="'
        + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in iou_pts)
        + '"/>'
    )
    lines.append(
        '<polyline fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="5,3" points="'
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in ov_pts)
        + '"/>'
    )
    for x, y, _ in iou_pts:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#1d4ed8"/>')
    for x, y in ov_pts:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="#dc2626"/>')

    lines.append(
        '<text x="560" y="502" class="tick">'
        "Solid blue: Voxel IoU | Dashed red: Internal channel void overcure rate"
        "</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def run_all() -> dict[str, object]:
    t0 = time.perf_counter()
    cfg = LightSheetConfig()
    op = LightSheetOperator(cfg)
    target = make_microfluidic_phantom(cfg)

    verification = _verify_adjoint_and_grad(op, target)

    p_naive = solve_naive_baseline(op, target)
    p_bl = solve_beer_lambert_baseline(op, target)
    p_fista, loss_hist = optimize_adjoint_fista(op, target)

    doses = {
        "naive": op.forward(p_naive),
        "beer_lambert": op.forward(p_bl),
        "adjoint_fista": op.forward(p_fista),
    }

    methods = {
        name: asdict(evaluate_dose(dose, target, cure_threshold=cfg.cure_threshold))
        for name, dose in doses.items()
    }
    jitter = audit_stage_sync_jitter(op, p_fista, target)
    f32_audit = audit_float32_dose_accumulation(
        doses["adjoint_fista"], cure_threshold=cfg.cure_threshold
    )

    summary: dict[str, object] = {
        "config": asdict(cfg),
        "verification": verification,
        "fista_initial_loss": round(loss_hist[0], 4),
        "fista_final_loss": round(loss_hist[-1], 4),
        "methods": methods,
        "stage_sync_jitter": jitter,
        "float32_accumulation_audit": f32_audit,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(
        render_comparison_svg(target, doses, summary), encoding="utf-8", newline="\n"
    )
    return summary


def main() -> None:
    summary = run_all()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
