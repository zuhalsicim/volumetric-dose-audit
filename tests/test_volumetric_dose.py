# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Scientific and numerical invariant tests for dual-color light-sheet inverse dose optimization."""

from __future__ import annotations

import numpy as np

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


def test_adjoint_inner_product_identity_holds_to_machine_precision() -> None:
    cfg = LightSheetConfig(nx=32, nz=32)
    op = LightSheetOperator(cfg)
    rng = np.random.default_rng(7)
    p = rng.standard_normal((cfg.nz, cfg.nx))
    r = rng.standard_normal((cfg.nz, cfg.nx))

    lhs = float(np.sum(op.forward(p) * r))
    rhs = float(np.sum(p * op.adjoint(r)))
    assert abs(lhs - rhs) / abs(lhs) < 1.0e-13


def test_analytical_gradient_matches_central_finite_differences() -> None:
    cfg = LightSheetConfig(nx=24, nz=24)
    op = LightSheetOperator(cfg)
    target = make_microfluidic_phantom(cfg)
    rng = np.random.default_rng(11)
    p = rng.uniform(0.0, 2.0, size=(cfg.nz, cfg.nx))

    _, grad = _objective_and_grad(
        op, p, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
    )
    eps = 1.0e-6
    for iz, ix in [(5, 5), (12, 12), (18, 19)]:
        p_hi = p.copy()
        p_lo = p.copy()
        p_hi[iz, ix] += eps
        p_lo[iz, ix] -= eps
        f_hi, _ = _objective_and_grad(
            op, p_hi, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
        )
        f_lo, _ = _objective_and_grad(
            op, p_lo, target, dose_hi=1.25, dose_lo=0.72, void_weight=3.0, l2_reg=1.0e-4
        )
        fd = (f_hi - f_lo) / (2.0 * eps)
        assert abs(fd - float(grad[iz, ix])) / max(abs(fd), 1.0) < 1.0e-7


def test_adjoint_fista_beats_naive_and_beer_lambert_with_lower_void_overcure() -> None:
    cfg = LightSheetConfig()
    op = LightSheetOperator(cfg)
    target = make_microfluidic_phantom(cfg)

    m_naive = evaluate_dose(op.forward(solve_naive_baseline(op, target)), target)
    m_bl = evaluate_dose(op.forward(solve_beer_lambert_baseline(op, target)), target)
    p_opt, hist = optimize_adjoint_fista(op, target, steps=220)
    m_opt = evaluate_dose(op.forward(p_opt), target)

    assert np.all(p_opt >= 0.0)
    assert np.all(p_opt <= cfg.max_intensity)
    assert hist[-1] < hist[0] * 0.1
    assert m_opt.voxel_iou > m_naive.voxel_iou + 0.25
    assert m_opt.voxel_iou > m_bl.voxel_iou + 0.10
    assert m_bl.max_void_dose > cfg.cure_threshold
    assert m_opt.max_void_dose < 0.95
    assert m_opt.void_overcure_rate == 0.0
    assert m_opt.void_overcure_rate < m_naive.void_overcure_rate
    assert m_opt.dose_margin > m_bl.dose_margin + 0.4


def test_stage_sync_jitter_degrades_iou_and_kahan_cuts_float32_error() -> None:
    cfg = LightSheetConfig(nx=48, nz=48)
    op = LightSheetOperator(cfg)
    target = make_microfluidic_phantom(cfg)
    p_opt, _ = optimize_adjoint_fista(op, target, steps=120)

    jitter = audit_stage_sync_jitter(op, p_opt, target, shifts_um=(0.0, 100.0, 200.0))
    assert jitter[0]["voxel_iou"] > jitter[-1]["voxel_iou"]

    dose_opt = op.forward(p_opt)
    f32_rows = audit_float32_dose_accumulation(dose_opt, substeps_list=(512, 2048))
    assert float(f32_rows[-1]["kahan_f32_max_abs_err"]) < float(
        f32_rows[-1]["naive_f32_max_abs_err"]
    )
