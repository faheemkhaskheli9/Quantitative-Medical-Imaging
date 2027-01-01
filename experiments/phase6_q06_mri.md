# Phase 6 — Synthetic MRI k-space operators & Q06 reconstruction baselines

Backlog: QMI-016 and QMI-017, IN PROGRESS.

## Plan
1. **Forward & inverse operators (`reconstruction.py`, QMI-016):** centered unitary 2-D Fourier operators (`fft2c`, `ifft2c`, Parseval-preserving), deterministic 1-D phase-encoding Cartesian undersampling masks (`R=1, 2, 4` with fully sampled low-frequency ACS center), and complex Gaussian k-space noise.
2. **Reconstruction baselines (`run_q06`, QMI-017):** compare `zero_filled`, `tv_dc_moderate` (smooth isotropic TV with hard k-space data-consistency projection), and `tv_soft_strong` (strong TV without hard DC projection) across 6 synthetic 64×64 phantoms with known focal-lesion ROIs. Report global fidelity (`NMSE`, `SSIM`), sampled k-space DC residual, and downstream focal-lesion ROI bias / Dice separately (H5).

## Reproduce
```bash
qmi run q06 --output runs/q06-toy
```

## Measured synthetic pilot results (seed=17, 6 phantoms, 64×64)
| R | Noise σ | Method | Mean NMSE | Mean SSIM | Max DC err | Mean lesion bias | Mean lesion rel err | Mean ROI Dice |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.00 | `zero_filled` / `tv_dc_moderate` | 0.0000 | 1.0000 | 3.09e-16 | +0.0000 | 0.000 | 1.000 |
| 2 | 0.00 | `zero_filled` | 0.0390 | 0.6833 | 2.64e-16 | −0.1022 | 0.119 | 0.990 |
| 2 | 0.00 | `tv_dc_moderate` | 0.0050 | 0.7968 | 2.62e-16 | −0.0436 | 0.050 | 1.000 |
| 2 | 0.02 | `tv_dc_moderate` | 0.0136 | **0.5165** | 2.78e-16 | −0.0572 | **0.066** | **1.000** |
| 4 | 0.00 | `zero_filled` | 0.0518 | 0.6698 | 2.27e-16 | −0.1437 | 0.167 | 0.950 |
| 4 | 0.00 | `tv_dc_moderate` | 0.0191 | 0.7122 | 2.46e-16 | **−0.0988** | **0.115** | **0.997** |
| 4 | 0.00 | `tv_soft_strong` | 0.0714 | 0.2780 | 1.50e-01 | −0.1759 | 0.206 | 0.864 |

## Verification and adversarial review
- Unit tests: 24 passed (`test_reconstruction.py` verifies `fft2c`/`ifft2c` round-trip and Parseval norm preservation, exact `R=1` reconstruction, hard vs. soft k-space data consistency, SSIM, and CLI smoke).
- **Interpretation (H5):** global SSIM and downstream ROI quantification decouple in both directions—at `R=4, σ=0`, `tv_dc_moderate` achieves `roi_dice=0.997` yet underestimates focal lesion magnitude by `11.5%`, while adding `σ=0.02` noise at `R=2` drops global SSIM from `0.7968` to `0.5165` even though lesion ROI Dice remains `1.000` (`5.0% → 6.6%` relative error).
- **Limitations:** synthetic single-coil 2-D Cartesian phantoms only; reconstructed magnitudes are arbitrary intensity units, not quantitative physical concentrations. fastMRI access (QMI-019) and learned unrolled networks (QMI-020) remain deferred.
