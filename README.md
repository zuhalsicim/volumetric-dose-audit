# volumetric-dose-audit

Reproducible 2D `(x, z)` forward optics model, exact analytical adjoint inverse-dose optimizer, and synchronization/precision failure-mode audit for dual-color intersecting light-sheet volumetric photopolymerization.

![Dual-color light-sheet inverse dose comparison](docs/volumetric_dose_comparison.svg)

## Physical Mechanism Modeled

In dual-color volumetric light-sheet printing, a focused excitation sheet moves along the scan axis `z` while an orthogonal projector modulates slice intensities `P[s, x]`. Three physical effects distort the delivered dose field `D = F(P)` inside a resin vat (`8 mm x 8 mm`, `80 x 80` grid, `100 um` voxel spacing):

- **Dual-axis Beer-Lambert attenuation:** exponential decay along the light-sheet propagation axis `x` (`alpha_sheet = 0.14 mm^-1`) and the orthogonal projector path `z` (`alpha_proj = 0.10 mm^-1`).
- **Gaussian light-sheet divergence:** beam half-width `w(x) = w_0 * sqrt(1 + (x / x_R)^2)` (`w_0 = 130 um`, `x_R = 2.4 mm`) broadens away from focus.
- **Causal latent-photoinitiator decay:** excited molecules remain active briefly as the sheet advances along `+z` (`L_decay = 180 um`), producing an asymmetric trailing tail that bleeds dose into adjacent void channels.

The linear forward map `F(P)` and its analytical adjoint `F^T(R)` satisfy the inner-product adjoint identity `|<F(P), R> - <P, F^T(R)>| / |<F(P), R>| = 1.451e-15` and match central finite differences on the asymmetric hinge-squared objective to `6.121e-8`.

## Benchmark Results (Microfluidic Channel Phantom, `D_th = 1.0`)

Every figure below is computed deterministically by `python scripts/run_benchmark.py` (`0.23 s` on CPU) and stored in [results/benchmark_summary.json](results/benchmark_summary.json):

| Method | Overall Voxel IoU | Far-Side IoU | Void Overcure Rate | Max Void Dose (`< 1.0` safe) | Dose Margin (`P5_solid - P95_void`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive center-calibrated binary slicing | `0.6716` | `0.4817` | `4.39%` | `1.474` | `-0.354` |
| Analytical Beer-Lambert gain pre-compensation | `0.8429` | `0.8425` | `0.35%` | `1.124` | `-0.273` |
| Exact-adjoint FISTA (`0 <= P <= 7.0`, asymmetric void penalty) | `0.9970` | `0.9966` | `0.00%` | `0.883` | `+0.394` |

### Failure-Mode Audits

- **Axial stage-synchronization jitter (`Adjoint FISTA`):** shifting projector frames relative to the moving light sheet degrades voxel IoU from `0.9970` (`0 um`) to `0.9194` (`50 um`), `0.8520` (`100 um`, `10.7%` micro-channel overcure), and `0.7291` (`200 um`, `21.1%` overcure).
- **Incremental `float32` vs Kahan dose accumulation:** summing `4,096` fine scan increments in naive `float32` accumulates `1.267e-4` max absolute dose drift compared to `1.20e-7` under Kahan-compensated `float32` (`1,056x` lower drift).

### Full 3D `128 x 128 x 128` (`2,097,152` Voxels) CUDA Warp Benchmark

Extending the exact operator to a full 3D microfluidic manifold (`3` branching cylindrical channels plus cross-manifold risers and a central suspended bead, `adjoint_3d_inner_product_rel_err = 1.443e-16`) via [scripts/run_3d_gpu_benchmark.py](scripts/run_3d_gpu_benchmark.py) on an `NVIDIA GeForce RTX 3050 Laptop GPU` (`sm_86`, `Warp 1.20.1`, raw results in [results/rtx3050_3d_128_summary.json](results/rtx3050_3d_128_summary.json)):

| 3D Method (`128^3 = 2.1M` Voxels) | Overall Voxel IoU | Far-Side IoU | Void Overcure Rate | Max Void Dose | Dose Margin | GPU Time (`180` Steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive center-calibrated 3D slicing | `0.8165` | `0.6783` | `7.90%` | `1.916` | `-0.315` | baseline |
| Analytical Beer-Lambert 3D gain | `0.9294` | `0.9292` | `0.97%` | `1.169` | `-0.124` | baseline |
| Exact-adjoint 3D FISTA (`fp64`) | `0.9960` | `0.9926` | `0.00%` | `0.901` | `+0.427` | `8.04 s` (`44.7 ms/iter`) |
| Exact-adjoint 3D FISTA (`fp32`, verified in `fp64` optics) | `0.9960` | `0.9926` | `0.00%` | `0.901` | `+0.427` | `6.24 s` (`34.7 ms/iter`) |

## Running Locally

```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_benchmark.py
```

## Scope and Limits

This repository models a 2D scalar `(x, z)` cross-section with a linear intensity-to-dose forward operator and sharp threshold curing. It does not model 3D refractive-index mismatch, oxygen inhibition reaction-diffusion kinetics, or nonlinear resin shrinkage during polymerization.
