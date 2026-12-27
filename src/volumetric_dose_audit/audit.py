# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Stage-synchronization jitter and float32 incremental dose accumulation failure-mode audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from volumetric_dose_audit.forward import LightSheetOperator
from volumetric_dose_audit.inverse import evaluate_dose


@dataclass(frozen=True)
class SyncJitterPoint:
    """Geometry fidelity under a calibrated axial stage-synchronization offset."""

    shift_um: float
    voxel_iou: float
    void_overcure_rate: float
    far_side_iou: float


@dataclass(frozen=True)
class PrecisionAccumPoint:
    """Voxel boundary flip audit for incremental float32 vs float64 dose summation."""

    substeps: int
    naive_f32_max_abs_err: float
    kahan_f32_max_abs_err: float
    naive_f32_voxel_flips: int
    kahan_f32_voxel_flips: int


def audit_stage_sync_jitter(
    op: LightSheetOperator,
    projection: NDArray[np.float64],
    target: NDArray[np.bool_],
    *,
    shifts_um: tuple[float, ...] = (0.0, 25.0, 50.0, 100.0, 150.0, 200.0),
) -> list[dict[str, float]]:
    """Measure voxel IoU and void overcure degradation across axial stage-sync errors."""
    records: list[dict[str, float]] = []
    for shift_um in shifts_um:
        dose = op.forward(projection, z_shift_mm=shift_um * 1.0e-3)
        m = evaluate_dose(dose, target, cure_threshold=op.config.cure_threshold)
        records.append(
            asdict(
                SyncJitterPoint(
                    shift_um=float(shift_um),
                    voxel_iou=m.voxel_iou,
                    void_overcure_rate=m.void_overcure_rate,
                    far_side_iou=m.far_side_iou,
                )
            )
        )
    return records


def audit_float32_dose_accumulation(
    dose_exact: NDArray[np.float64],
    *,
    cure_threshold: float = 1.0,
    substeps_list: tuple[int, ...] = (256, 1024, 4096),
) -> list[dict[str, float | int]]:
    """Audit incremental float32 accumulation error and threshold flips across fine scan steps."""
    # Simulate a realistic pre-exposure background bias + fine incremental sub-slice exposures
    # where total delivered dose crosses cure_threshold.
    exact_cured = dose_exact >= cure_threshold
    rows: list[dict[str, float | int]] = []

    for substeps in substeps_list:
        inc64 = dose_exact / float(substeps)
        inc32 = inc64.astype(np.float32)

        # Naive sequential float32 accumulation
        acc_naive = np.zeros_like(inc32, dtype=np.float32)
        for _ in range(substeps):
            acc_naive = np.add(acc_naive, inc32, dtype=np.float32)

        # Kahan-compensated float32 accumulation
        acc_kahan = np.zeros_like(inc32, dtype=np.float32)
        comp = np.zeros_like(inc32, dtype=np.float32)
        for _ in range(substeps):
            y = np.subtract(inc32, comp, dtype=np.float32)
            t = np.add(acc_kahan, y, dtype=np.float32)
            comp = np.subtract(np.subtract(t, acc_kahan, dtype=np.float32), y, dtype=np.float32)
            acc_kahan = t

        naive_err = float(np.max(np.abs(acc_naive.astype(np.float64) - dose_exact)))
        kahan_err = float(np.max(np.abs(acc_kahan.astype(np.float64) - dose_exact)))
        naive_flips = int(np.sum((acc_naive >= cure_threshold) != exact_cured))
        kahan_flips = int(np.sum((acc_kahan >= cure_threshold) != exact_cured))

        rows.append(
            asdict(
                PrecisionAccumPoint(
                    substeps=substeps,
                    naive_f32_max_abs_err=round(naive_err, 8),
                    kahan_f32_max_abs_err=round(kahan_err, 8),
                    naive_f32_voxel_flips=naive_flips,
                    kahan_f32_voxel_flips=kahan_flips,
                )
            )
        )

    return rows
