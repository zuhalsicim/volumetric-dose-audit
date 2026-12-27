# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Forward and exact adjoint operators for dual-color intersecting light-sheet printing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LightSheetConfig:
    """Physical parameters for a 2D (x, z) cross-section of a dual-color resin vat."""

    nx: int = 80
    nz: int = 80
    width_mm: float = 8.0
    depth_mm: float = 8.0
    waist_mm: float = 0.13
    rayleigh_mm: float = 2.4
    alpha_sheet_inv_mm: float = 0.14
    alpha_proj_inv_mm: float = 0.10
    latent_decay_mm: float = 0.18
    cure_threshold: float = 1.0
    max_intensity: float = 7.0


class LightSheetOperator:
    """Exact discrete linear operator D = F(P) and its analytical adjoint F^T(R).

    Axis convention:
    - x: light-sheet propagation axis across the resin vat [-width/2, +width/2].
    - z: stage scan and orthogonal projector propagation axis [-depth/2, +depth/2].
    - P has shape (nz, nx): projected slice intensity at scan slice s and column x.
    - D has shape (nz, nx): delivered polymerized dose at voxel (z, x).
    """

    def __init__(self, config: LightSheetConfig | None = None) -> None:
        self.config = config or LightSheetConfig()
        c = self.config
        self.x_mm = np.linspace(-c.width_mm / 2.0, c.width_mm / 2.0, c.nx, dtype=np.float64)
        self.z_mm = np.linspace(-c.depth_mm / 2.0, c.depth_mm / 2.0, c.nz, dtype=np.float64)
        self.dx_mm = float(self.x_mm[1] - self.x_mm[0])
        self.dz_mm = float(self.z_mm[1] - self.z_mm[0])

        # Gaussian light-sheet half-width w(x) diverging away from focus at x = 0.
        self.sheet_waist_mm = c.waist_mm * np.sqrt(1.0 + (self.x_mm / c.rayleigh_mm) ** 2)

        # Beer-Lambert attenuation along light-sheet (+x) and projector (+z) propagation.
        self.sheet_atten = np.exp(-c.alpha_sheet_inv_mm * (self.x_mm - self.x_mm[0]))
        self.proj_atten = np.exp(-c.alpha_proj_inv_mm * (self.z_mm - self.z_mm[0]))

        # Column-wise exact transfer tensor M[x, z, s] mapping slice s to voxel z at column x.
        self._kernel = self._build_transfer_tensor(z_shift_mm=0.0)

    def _build_transfer_tensor(self, *, z_shift_mm: float) -> NDArray[np.float64]:
        """Build column-wise transfer tensor M[x, z, s] for optional stage sync shift."""
        c = self.config
        # dz_mat[z, s] = z_z - (z_s + shift)
        dz_mat = self.z_mm[:, None] - (self.z_mm[None, :] + z_shift_mm)
        tensor = np.empty((c.nx, c.nz, c.nz), dtype=np.float64)

        for ix in range(c.nx):
            sigma = float(self.sheet_waist_mm[ix])
            # Gaussian sheet profile convolved discretely with causal latent-state decay along +z.
            gauss = np.exp(-0.5 * (dz_mat / sigma) ** 2)
            if c.latent_decay_mm > 0.0:
                # Causal trailing tail for z >= z_s (molecules excited earlier stay active)
                k_len = c.nz
                lags = np.arange(k_len, dtype=np.float64) * self.dz_mm
                exp_1d = np.exp(-lags / c.latent_decay_mm)
                exp_1d /= float(np.sum(exp_1d))
                idx = np.arange(c.nz)
                diff = idx[:, None] - idx[None, :]
                causal_mat = np.where(diff >= 0, exp_1d[np.clip(diff, 0, k_len - 1)], 0.0)
                psf = causal_mat @ gauss
            else:
                psf = gauss
            # Normalize per-column kernel so uniform unit projection without attenuation yields 1.0
            col_norm = np.sum(psf, axis=1, keepdims=True)
            psf = psf / np.maximum(col_norm, 1.0e-12)
            tensor[ix] = (self.proj_atten[:, None] * self.sheet_atten[ix]) * psf

        return tensor

    def forward(
        self,
        projection: NDArray[np.float64],
        *,
        z_shift_mm: float = 0.0,
    ) -> NDArray[np.float64]:
        """Compute delivered dose field D[z, x] from slice projection stack P[s, x]."""
        p = np.asarray(projection, dtype=np.float64)
        kernel = (
            self._kernel
            if z_shift_mm == 0.0
            else self._build_transfer_tensor(z_shift_mm=z_shift_mm)
        )
        return np.asarray(np.einsum("xzs,sx->zx", kernel, p, optimize=True), dtype=np.float64)

    def adjoint(
        self,
        residual: NDArray[np.float64],
        *,
        z_shift_mm: float = 0.0,
    ) -> NDArray[np.float64]:
        """Exact analytical adjoint F^T(R) returning gradient wrt projection stack P[s, x]."""
        r = np.asarray(residual, dtype=np.float64)
        kernel = (
            self._kernel
            if z_shift_mm == 0.0
            else self._build_transfer_tensor(z_shift_mm=z_shift_mm)
        )
        return np.asarray(np.einsum("xzs,zx->sx", kernel, r, optimize=True), dtype=np.float64)


def make_microfluidic_phantom(config: LightSheetConfig | None = None) -> NDArray[np.bool_]:
    """Create a 2D (z, x) hollow microfluidic block with internal channels and fine septa."""
    c = config or LightSheetConfig()
    x = np.linspace(-1.0, 1.0, c.nx)
    z = np.linspace(-1.0, 1.0, c.nz)
    zz, xx = np.meshgrid(z, x, indexing="ij")

    # Outer structural manifold spanning near-side to far-side of the resin vat.
    solid = (np.abs(xx) <= 0.78) & (np.abs(zz) <= 0.72)

    # Three horizontal micro-channels spanning across x (tests axial z-bleed and attenuation).
    ch1 = (np.abs(xx) <= 0.62) & (np.abs(zz + 0.36) <= 0.085)
    ch2 = (np.abs(xx) <= 0.62) & (np.abs(zz - 0.00) <= 0.085)
    ch3 = (np.abs(xx) <= 0.62) & (np.abs(zz - 0.36) <= 0.085)

    # Vertical manifold risers connecting the channels on left and right sides.
    riser_l = (np.abs(xx + 0.50) <= 0.075) & (np.abs(zz) <= 0.44)
    riser_r = (np.abs(xx - 0.50) <= 0.075) & (np.abs(zz) <= 0.44)

    # Central fine pillar island inside middle channel (tests resolution retention).
    pillar = (xx**2 + zz**2) <= 0.045**2

    hollow = ch1 | ch2 | ch3 | riser_l | riser_r
    mask: NDArray[np.bool_] = (solid & (~hollow)) | pillar
    return mask
