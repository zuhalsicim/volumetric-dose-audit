# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""3D 128^3 (2.1M voxels) dual-color light-sheet adjoint FISTA on NVIDIA Warp CUDA."""

from __future__ import annotations

import json
import math
import pathlib
import time

import numpy as np
import warp as wp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "rtx3050_3d_128_summary.json"


@wp.kernel
def _fwd_3d_f64(
    kernel: wp.array3d(dtype=wp.float64),  # (nx, nz, ns)
    proj: wp.array3d(dtype=wp.float64),    # (ns, ny, nx)
    dose: wp.array3d(dtype=wp.float64),    # (nz, ny, nx)
    ns: int,
):
    iz, iy, ix = wp.tid()
    acc = wp.float64(0.0)
    for s in range(ns):
        acc += kernel[ix, iz, s] * proj[s, iy, ix]
    dose[iz, iy, ix] = acc


@wp.kernel
def _adj_3d_f64(
    kernel: wp.array3d(dtype=wp.float64),  # (nx, nz, ns)
    resid: wp.array3d(dtype=wp.float64),   # (nz, ny, nx)
    grad: wp.array3d(dtype=wp.float64),    # (ns, ny, nx)
    nz: int,
):
    s, iy, ix = wp.tid()
    acc = wp.float64(0.0)
    for iz in range(nz):
        acc += kernel[ix, iz, s] * resid[iz, iy, ix]
    grad[s, iy, ix] = acc


@wp.kernel
def _fwd_3d_f32(
    kernel: wp.array3d(dtype=wp.float32),
    proj: wp.array3d(dtype=wp.float32),
    dose: wp.array3d(dtype=wp.float32),
    ns: int,
):
    iz, iy, ix = wp.tid()
    acc = wp.float32(0.0)
    for s in range(ns):
        acc += kernel[ix, iz, s] * proj[s, iy, ix]
    dose[iz, iy, ix] = acc


@wp.kernel
def _adj_3d_f32(
    kernel: wp.array3d(dtype=wp.float32),
    resid: wp.array3d(dtype=wp.float32),
    grad: wp.array3d(dtype=wp.float32),
    nz: int,
):
    s, iy, ix = wp.tid()
    acc = wp.float32(0.0)
    for iz in range(nz):
        acc += kernel[ix, iz, s] * resid[iz, iy, ix]
    grad[s, iy, ix] = acc


@wp.kernel
def _hinge_resid_f64(
    dose: wp.array3d(dtype=wp.float64),
    target: wp.array3d(dtype=wp.float64),
    resid: wp.array3d(dtype=wp.float64),
):
    iz, iy, ix = wp.tid()
    d = dose[iz, iy, ix]
    t = target[iz, iy, ix]
    under = wp.max(wp.float64(0.0), wp.float64(1.25) - d) * t
    over = wp.max(wp.float64(0.0), d - wp.float64(0.72)) * (wp.float64(1.0) - t)
    resid[iz, iy, ix] = -under + wp.float64(3.0) * over


@wp.kernel
def _hinge_resid_f32(
    dose: wp.array3d(dtype=wp.float32),
    target: wp.array3d(dtype=wp.float32),
    resid: wp.array3d(dtype=wp.float32),
):
    iz, iy, ix = wp.tid()
    d = dose[iz, iy, ix]
    t = target[iz, iy, ix]
    under = wp.max(wp.float32(0.0), wp.float32(1.25) - d) * t
    over = wp.max(wp.float32(0.0), d - wp.float32(0.72)) * (wp.float32(1.0) - t)
    resid[iz, iy, ix] = -under + wp.float32(3.0) * over


@wp.kernel
def _fista_update_f64(
    y: wp.array3d(dtype=wp.float64),
    grad: wp.array3d(dtype=wp.float64),
    p_prev: wp.array3d(dtype=wp.float64),
    p_next: wp.array3d(dtype=wp.float64),
    y_next: wp.array3d(dtype=wp.float64),
    step_sz: wp.float64,
    beta: wp.float64,
):
    s, iy, ix = wp.tid()
    yv = y[s, iy, ix]
    g = grad[s, iy, ix] + wp.float64(1.0e-4) * yv
    pn = wp.clamp(yv - step_sz * g, wp.float64(0.0), wp.float64(7.0))
    p_next[s, iy, ix] = pn
    y_next[s, iy, ix] = pn + beta * (pn - p_prev[s, iy, ix])


@wp.kernel
def _fista_update_f32(
    y: wp.array3d(dtype=wp.float32),
    grad: wp.array3d(dtype=wp.float32),
    p_prev: wp.array3d(dtype=wp.float32),
    p_next: wp.array3d(dtype=wp.float32),
    y_next: wp.array3d(dtype=wp.float32),
    step_sz: wp.float32,
    beta: wp.float32,
):
    s, iy, ix = wp.tid()
    yv = y[s, iy, ix]
    g = grad[s, iy, ix] + wp.float32(1.0e-4) * yv
    pn = wp.clamp(yv - step_sz * g, wp.float32(0.0), wp.float32(7.0))
    p_next[s, iy, ix] = pn
    y_next[s, iy, ix] = pn + beta * (pn - p_prev[s, iy, ix])


def build_3d_problem(n: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    width_mm, depth_mm = 8.0, 8.0
    waist_mm, rayleigh_mm = 0.13, 2.4
    alpha_sheet, alpha_proj, latent_decay = 0.14, 0.10, 0.18

    x = np.linspace(-width_mm / 2.0, width_mm / 2.0, n, dtype=np.float64)
    z = np.linspace(-depth_mm / 2.0, depth_mm / 2.0, n, dtype=np.float64)
    dz_mm = float(z[1] - z[0])

    sheet_waist = waist_mm * np.sqrt(1.0 + (x / rayleigh_mm) ** 2)
    sheet_atten = np.exp(-alpha_sheet * (x - x[0]))
    proj_atten = np.exp(-alpha_proj * (z - z[0]))

    dz_mat = z[:, None] - z[None, :]
    lags = np.arange(n, dtype=np.float64) * dz_mm
    exp_1d = np.exp(-lags / latent_decay)
    exp_1d /= float(np.sum(exp_1d))
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    causal_mat = np.where(diff >= 0, exp_1d[np.clip(diff, 0, n - 1)], 0.0)

    kernel = np.empty((n, n, n), dtype=np.float64)
    for ix in range(n):
        gauss = np.exp(-0.5 * (dz_mat / sheet_waist[ix]) ** 2)
        psf = causal_mat @ gauss
        psf /= np.maximum(np.sum(psf, axis=1, keepdims=True), 1.0e-12)
        kernel[ix] = (proj_atten[:, None] * sheet_atten[ix]) * psf

    g = np.linspace(-1.0, 1.0, n)
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    solid = (np.abs(xx) <= 0.76) & (np.abs(yy) <= 0.76) & (np.abs(zz) <= 0.70)
    c1 = (np.abs(xx) <= 0.62) & ((yy + 0.34) ** 2 + (zz + 0.32) ** 2 <= 0.11**2)
    c2 = (np.abs(xx) <= 0.62) & (yy**2 + zz**2 <= 0.13**2)
    c3 = (np.abs(xx) <= 0.62) & ((yy - 0.34) ** 2 + (zz - 0.32) ** 2 <= 0.11**2)
    y_l = (np.abs(yy) <= 0.45) & ((xx + 0.48) ** 2 + zz**2 <= 0.095**2)
    y_r = (np.abs(yy) <= 0.45) & ((xx - 0.48) ** 2 + zz**2 <= 0.095**2)
    bead = (xx**2 + yy**2 + zz**2) <= 0.055**2
    target = (solid & (~(c1 | c2 | c3 | y_l | y_r))) | bead
    return kernel, sheet_atten, proj_atten, target


def eval_3d(dose: np.ndarray, target: np.ndarray, th: float = 1.0) -> dict[str, float]:
    cured = dose >= th
    inter = int(np.sum(cured & target))
    union = int(np.sum(cured | target))
    iou = inter / max(union, 1)

    z_any = np.any(target, axis=(1, 2))
    y_any = np.any(target, axis=(0, 2))
    x_any = np.any(target, axis=(0, 1))
    z0, z1 = int(np.argmax(z_any)), int(len(z_any) - 1 - np.argmax(z_any[::-1]))
    y0, y1 = int(np.argmax(y_any)), int(len(y_any) - 1 - np.argmax(y_any[::-1]))
    x0, x1 = int(np.argmax(x_any)), int(len(x_any) - 1 - np.argmax(x_any[::-1]))
    bbox = np.zeros_like(target, dtype=bool)
    bbox[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1] = True
    internal_void = bbox & (~target)

    void_over = int(np.sum(cured & internal_void)) / max(int(np.sum(internal_void)), 1)
    mid_x = dose.shape[2] // 2
    far_iou = float(
        np.sum(cured[:, :, mid_x:] & target[:, :, mid_x:])
        / max(int(np.sum(cured[:, :, mid_x:] | target[:, :, mid_x:])), 1)
    )
    margin = float(np.percentile(dose[target], 5) - np.percentile(dose[internal_void], 95))
    return {
        "voxel_iou": round(iou, 6),
        "far_side_iou": round(far_iou, 6),
        "void_overcure_rate": round(void_over, 6),
        "max_void_dose": round(float(np.max(dose[internal_void])), 6),
        "min_target_dose": round(float(np.min(dose[target])), 6),
        "dose_margin": round(margin, 6),
    }


def main() -> None:
    wp.init()
    dev = wp.get_device("cuda:0")
    n = 128
    kernel_np, sheet_np, proj_np, target_np = build_3d_problem(n)
    k64 = wp.array(kernel_np, dtype=wp.float64, device=dev)
    k32 = wp.array(kernel_np.astype(np.float32), dtype=wp.float32, device=dev)
    t64 = wp.array(target_np.astype(np.float64), dtype=wp.float64, device=dev)
    t32 = wp.array(target_np.astype(np.float32), dtype=wp.float32, device=dev)

    # Exact 3D adjoint inner-product check
    rng = np.random.default_rng(7)
    rp_np = rng.standard_normal((n, n, n))
    rr_np = rng.standard_normal((n, n, n))
    rp_wp = wp.array(rp_np, dtype=wp.float64, device=dev)
    rr_wp = wp.array(rr_np, dtype=wp.float64, device=dev)
    fp_wp = wp.zeros_like(rp_wp)
    atr_wp = wp.zeros_like(rp_wp)
    wp.launch(_fwd_3d_f64, dim=(n, n, n), inputs=[k64, rp_wp, fp_wp, n], device=dev)
    wp.launch(_adj_3d_f64, dim=(n, n, n), inputs=[k64, rr_wp, atr_wp, n], device=dev)
    wp.synchronize()
    lhs = float(np.sum(fp_wp.numpy() * rr_np))
    rhs = float(np.sum(rp_np * atr_wp.numpy()))
    adj_err = abs(lhs - rhs) / abs(lhs)

    # Baselines evaluated in exact fp64 on GPU
    center_att = float(sheet_np[n // 2] * proj_np[n // 2])
    p_naive_np = np.clip(target_np.astype(np.float64) * (1.45 / center_att), 0.0, 7.0)
    inv_att = 1.0 / (proj_np[:, None, None] * sheet_np[None, None, :])
    p_bl_np = np.clip(target_np.astype(np.float64) * 1.45 * inv_att, 0.0, 7.0)

    def eval_proj_fp64(p_np: np.ndarray) -> dict[str, float]:
        pw = wp.array(p_np, dtype=wp.float64, device=dev)
        dw = wp.zeros_like(pw)
        wp.launch(_fwd_3d_f64, dim=(n, n, n), inputs=[k64, pw, dw, n], device=dev)
        wp.synchronize()
        return eval_3d(dw.numpy(), target_np)

    m_naive = eval_proj_fp64(p_naive_np)
    m_bl = eval_proj_fp64(p_bl_np)

    # Power-iteration Lipschitz bound (10 iters on GPU)
    v_wp = wp.array(rp_np / np.linalg.norm(rp_np), dtype=wp.float64, device=dev)
    tmp_wp = wp.zeros_like(v_wp)
    out_wp = wp.zeros_like(v_wp)
    sigma_sq = 1.0
    for _ in range(10):
        wp.launch(_fwd_3d_f64, dim=(n, n, n), inputs=[k64, v_wp, tmp_wp, n], device=dev)
        wp.launch(_adj_3d_f64, dim=(n, n, n), inputs=[k64, tmp_wp, out_wp, n], device=dev)
        wp.synchronize()
        u_np = out_wp.numpy()
        sigma_sq = float(np.linalg.norm(u_np))
        v_wp = wp.array(u_np / sigma_sq, dtype=wp.float64, device=dev)
    step_sz = 0.9 / (3.0 * sigma_sq + 1.0e-4)

    steps = 180
    p_init = np.clip(target_np.astype(np.float64) * 1.15 * inv_att, 0.0, 7.0)

    # Run 180-step FISTA in fp64 on RTX 3050
    p64 = wp.array(p_init.copy(), dtype=wp.float64, device=dev)
    y64 = wp.array(p_init.copy(), dtype=wp.float64, device=dev)
    pn64 = wp.zeros_like(p64)
    yn64 = wp.zeros_like(p64)
    d64 = wp.zeros_like(p64)
    r64 = wp.zeros_like(p64)
    g64 = wp.zeros_like(p64)
    # Warmup
    wp.launch(_fwd_3d_f64, dim=(n, n, n), inputs=[k64, y64, d64, n], device=dev)
    wp.launch(_hinge_resid_f64, dim=(n, n, n), inputs=[d64, t64, r64], device=dev)
    wp.launch(_adj_3d_f64, dim=(n, n, n), inputs=[k64, r64, g64, n], device=dev)
    wp.launch(
        _fista_update_f64,
        dim=(n, n, n),
        inputs=[y64, g64, p64, pn64, yn64, step_sz, 0.0],
        device=dev,
    )
    wp.synchronize()

    p64 = wp.array(p_init.copy(), dtype=wp.float64, device=dev)
    y64 = wp.array(p_init.copy(), dtype=wp.float64, device=dev)
    tk = 1.0
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        tk_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        beta = (tk - 1.0) / tk_next
        wp.launch(_fwd_3d_f64, dim=(n, n, n), inputs=[k64, y64, d64, n], device=dev)
        wp.launch(_hinge_resid_f64, dim=(n, n, n), inputs=[d64, t64, r64], device=dev)
        wp.launch(_adj_3d_f64, dim=(n, n, n), inputs=[k64, r64, g64, n], device=dev)
        wp.launch(
            _fista_update_f64,
            dim=(n, n, n),
            inputs=[y64, g64, p64, pn64, yn64, step_sz, beta],
            device=dev,
        )
        p64, pn64 = pn64, p64
        y64, yn64 = yn64, y64
        tk = tk_next
    wp.synchronize()
    dt64 = time.perf_counter() - t0
    p_opt_64 = p64.numpy()
    m_opt_64 = eval_proj_fp64(p_opt_64)

    # Run 180-step FISTA in fp32 on RTX 3050
    p32 = wp.array(p_init.astype(np.float32), dtype=wp.float32, device=dev)
    y32 = wp.array(p_init.astype(np.float32), dtype=wp.float32, device=dev)
    pn32 = wp.zeros_like(p32)
    yn32 = wp.zeros_like(p32)
    d32 = wp.zeros_like(p32)
    r32 = wp.zeros_like(p32)
    g32 = wp.zeros_like(p32)
    # Warmup
    wp.launch(_fwd_3d_f32, dim=(n, n, n), inputs=[k32, y32, d32, n], device=dev)
    wp.launch(_hinge_resid_f32, dim=(n, n, n), inputs=[d32, t32, r32], device=dev)
    wp.launch(_adj_3d_f32, dim=(n, n, n), inputs=[k32, r32, g32, n], device=dev)
    wp.launch(
        _fista_update_f32,
        dim=(n, n, n),
        inputs=[y32, g32, p32, pn32, yn32, np.float32(step_sz), np.float32(0.0)],
        device=dev,
    )
    wp.synchronize()

    p32 = wp.array(p_init.astype(np.float32), dtype=wp.float32, device=dev)
    y32 = wp.array(p_init.astype(np.float32), dtype=wp.float32, device=dev)
    tk = 1.0
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        tk_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        beta = (tk - 1.0) / tk_next
        wp.launch(_fwd_3d_f32, dim=(n, n, n), inputs=[k32, y32, d32, n], device=dev)
        wp.launch(_hinge_resid_f32, dim=(n, n, n), inputs=[d32, t32, r32], device=dev)
        wp.launch(_adj_3d_f32, dim=(n, n, n), inputs=[k32, r32, g32, n], device=dev)
        wp.launch(
            _fista_update_f32,
            dim=(n, n, n),
            inputs=[y32, g32, p32, pn32, yn32, np.float32(step_sz), np.float32(beta)],
            device=dev,
        )
        p32, pn32 = pn32, p32
        y32, yn32 = yn32, y32
        tk = tk_next
    wp.synchronize()
    dt32 = time.perf_counter() - t0
    p_opt_32 = p32.numpy().astype(np.float64)
    m_opt_32 = eval_proj_fp64(p_opt_32)
    proj_diff = float(np.max(np.abs(p_opt_32 - p_opt_64)))

    summary = {
        "gpu_name": dev.name,
        "arch": dev.arch,
        "warp_version": wp.__version__,
        "grid": [n, n, n],
        "total_voxels": n**3,
        "adjoint_3d_inner_product_rel_err": float(f"{adj_err:.3e}"),
        "baselines_fp64": {
            "naive": m_naive,
            "beer_lambert": m_bl,
        },
        "adjoint_fista_fp64": {
            "steps": steps,
            "total_s": round(dt64, 4),
            "ms_per_iter": round(dt64 * 1000.0 / steps, 3),
            "gvoxels_per_s": round((n**3 * steps) / dt64 / 1.0e9, 3),
            "metrics": m_opt_64,
        },
        "adjoint_fista_fp32": {
            "steps": steps,
            "total_s": round(dt32, 4),
            "ms_per_iter": round(dt32 * 1000.0 / steps, 3),
            "gvoxels_per_s": round((n**3 * steps) / dt32 / 1.0e9, 3),
            "fp32_over_fp64_speedup": round(dt64 / dt32, 2),
            "max_proj_diff_vs_fp64": round(proj_diff, 6),
            "exact_fp64_optics_metrics": m_opt_32,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
