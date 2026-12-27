# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Baseline compensations and FISTA adjoint inverse-dose optimizer with overcure safety bounds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from volumetric_dose_audit.forward import LightSheetOperator


@dataclass(frozen=True)
class DoseMetrics:
    """Physical fidelity and void-overcure metrics for a reconstructed volumetric print."""

    voxel_iou: float
    target_recall: float
    void_overcure_rate: float
    far_side_iou: float
    min_target_dose: float
    max_void_dose: float
    dose_margin: float


def evaluate_dose(
    dose: NDArray[np.float64],
    target: NDArray[np.bool_],
    *,
    cure_threshold: float = 1.0,
) -> DoseMetrics:
    """Evaluate polymerized binary geometry and void-channel safety margins against target."""
    cured = dose >= cure_threshold
    inter = int(np.sum(cured & target))
    union = int(np.sum(cured | target))
    iou = float(inter / max(union, 1))
    recall = float(inter / max(int(np.sum(target)), 1))

    # Measure void overcure strictly inside the bounding box of the printed part (micro-channels).
    rows = np.any(target, axis=1)
    cols = np.any(target, axis=0)
    r0, r1 = int(np.argmax(rows)), int(len(rows) - 1 - np.argmax(rows[::-1]))
    c0, c1 = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))
    bbox = np.zeros_like(target, dtype=bool)
    bbox[r0 : r1 + 1, c0 : c1 + 1] = True
    internal_void = bbox & (~target)

    void_overcured = int(np.sum(cured & internal_void))
    void_rate = float(void_overcured / max(int(np.sum(internal_void)), 1))

    # Far-side IoU (right half of the resin vat where Beer-Lambert attenuation is strongest).
    mid_x = dose.shape[1] // 2
    far_cured = cured[:, mid_x:]
    far_target = target[:, mid_x:]
    far_iou = float(
        np.sum(far_cured & far_target) / max(int(np.sum(far_cured | far_target)), 1)
    )

    min_t = float(np.min(dose[target]))
    max_v = float(np.max(dose[internal_void])) if np.any(internal_void) else 0.0
    margin = float(np.percentile(dose[target], 5) - np.percentile(dose[internal_void], 95))

    return DoseMetrics(
        voxel_iou=round(iou, 6),
        target_recall=round(recall, 6),
        void_overcure_rate=round(void_rate, 6),
        far_side_iou=round(far_iou, 6),
        min_target_dose=round(min_t, 6),
        max_void_dose=round(max_v, 6),
        dose_margin=round(margin, 6),
    )


def solve_naive_baseline(
    op: LightSheetOperator,
    target: NDArray[np.bool_],
    *,
    nominal_dose: float = 1.45,
) -> NDArray[np.float64]:
    """Uniform binary CAD slicing calibrated to vat center without spatial compensation."""
    center_atten = float(op.sheet_atten[op.config.nx // 2] * op.proj_atten[op.config.nz // 2])
    return np.asarray(
        np.clip(
            target.astype(np.float64) * (nominal_dose / max(center_atten, 1.0e-6)),
            0.0,
            op.config.max_intensity,
        ),
        dtype=np.float64,
    )


def solve_beer_lambert_baseline(
    op: LightSheetOperator,
    target: NDArray[np.bool_],
    *,
    nominal_dose: float = 1.45,
) -> NDArray[np.float64]:
    """Analytical Beer-Lambert gain pre-compensation without axial PSF deconvolution."""
    inv_atten = 1.0 / (op.proj_atten[:, None] * op.sheet_atten[None, :])
    return np.asarray(
        np.clip(
            target.astype(np.float64) * nominal_dose * inv_atten,
            0.0,
            op.config.max_intensity,
        ),
        dtype=np.float64,
    )


def _objective_and_grad(
    op: LightSheetOperator,
    projection: NDArray[np.float64],
    target: NDArray[np.bool_],
    *,
    dose_hi: float,
    dose_lo: float,
    void_weight: float,
    l2_reg: float,
) -> tuple[float, NDArray[np.float64]]:
    """Asymmetric hinge-squared dose objective and exact analytical adjoint gradient."""
    dose = op.forward(projection)
    t_mask = target.astype(np.float64)
    v_mask = 1.0 - t_mask

    under = np.maximum(0.0, dose_hi - dose) * t_mask
    over = np.maximum(0.0, dose - dose_lo) * v_mask

    loss = (
        0.5 * float(np.sum(under * under))
        + 0.5 * void_weight * float(np.sum(over * over))
        + 0.5 * l2_reg * float(np.sum(projection * projection))
    )
    d_loss_d_dose = -under + void_weight * over
    grad = op.adjoint(d_loss_d_dose) + l2_reg * projection
    return loss, grad


def _estimate_lipschitz(op: LightSheetOperator, void_weight: float, l2_reg: float) -> float:
    """Power-iteration upper bound on L = max_weight * ||F||_2^2 + l2_reg."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal((op.config.nz, op.config.nx))
    v /= float(np.linalg.norm(v))
    sigma_sq = 1.0
    for _ in range(15):
        fv = op.forward(v)
        ftfv = op.adjoint(fv)
        norm = float(np.linalg.norm(ftfv))
        if norm <= 1.0e-12:
            break
        v = ftfv / norm
        sigma_sq = norm
    return max(1.0, void_weight) * sigma_sq + l2_reg


def optimize_adjoint_fista(
    op: LightSheetOperator,
    target: NDArray[np.bool_],
    *,
    steps: int = 220,
    dose_hi: float = 1.25,
    dose_lo: float = 0.72,
    void_weight: float = 3.0,
    l2_reg: float = 1.0e-4,
) -> tuple[NDArray[np.float64], list[float]]:
    """Non-negative box-constrained FISTA optimization using the exact analytical adjoint."""
    p_init = solve_beer_lambert_baseline(op, target, nominal_dose=1.15)
    p = p_init.copy()
    y = p_init.copy()
    t = 1.0
    step_size = 0.9 / _estimate_lipschitz(op, void_weight, l2_reg)
    history: list[float] = []

    for _ in range(steps):
        loss, grad = _objective_and_grad(
            op,
            y,
            target,
            dose_hi=dose_hi,
            dose_lo=dose_lo,
            void_weight=void_weight,
            l2_reg=l2_reg,
        )
        history.append(loss)
        p_next = np.clip(y - step_size * grad, 0.0, op.config.max_intensity)
        # Adaptive restart when momentum opposes negative gradient for monotonic convergence.
        if float(np.sum((y - p_next) * (p_next - p))) > 0.0:
            t_next = 1.0
            y = p_next.copy()
        else:
            t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t * t)))
            y = p_next + ((t - 1.0) / t_next) * (p_next - p)
        p = p_next
        t = t_next

    return p, history
