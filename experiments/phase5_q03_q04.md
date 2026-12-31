# Phase 5 — Spacing/noise sensitivity (Q03) and ensemble volumetric uncertainty (Q04)

Backlog: QMI-012 and QMI-013, IN PROGRESS.

## Plan
1. **Q03 (`robustness.py`):** perturb held-out volumes with coarser anisotropic physical spacings (`1×1×2 mm`, `1.5×1.5×3 mm`) and additive Gaussian noise (`sigma=0.15, 0.35`), restoring predicted masks from resampled grids back to native physical coordinates (nearest-neighbor) before computing paired Dice and volume-error deltas against clean predictions.
2. **Q04 (`uncertainty.py`):** fit a 5-member bagged classical context ensemble (`2d` and `3d`) and **separately** report voxel-level calibration (`voxel_brier`, 10-bin `voxel_ece`, `mean_voxel_entropy`) and case-level volumetric uncertainty (ensemble range and 95% Student-t prediction interval coverage, width in mL, and Spearman rank correlation between ensemble volume SD and absolute volume error).

## Reproduce
```bash
qmi run q03 --output runs/q03-toy
qmi run q04 --output runs/q04-toy
```
Both commands also accept `--manifest /path/to/manifest.json` for authorized local NIfTI datasets.

## Measured synthetic pilot results
### Q03 (3 held-out phantoms, seed=17)
| Mode | Perturbation | Level | Mean Dice | Mean abs error (mL) | Paired Δ abs error (mL) | Paired Δ Dice |
|---|---|---|---|---|---|---|
| 2-D | clean | native | 0.9712 | 0.0370 | 0.0000 | 0.0000 |
| 2-D | spacing | `1×1×2 mm` | 0.9135 | 0.0413 | +0.0043 | −0.0577 |
| 2-D | spacing | `1.5×1.5×3 mm` | 0.8438 | 0.0780 | +0.0410 | −0.1274 |
| 2-D | noise | `sigma=0.35` | 0.8599 | 0.2133 | +0.1763 | −0.1112 |
| 3-D | clean | native | 0.9754 | 0.0317 | 0.0000 | 0.0000 |
| 3-D | spacing | `1×1×2 mm` | 0.9210 | 0.0307 | −0.0010 | −0.0544 |
| 3-D | spacing | `1.5×1.5×3 mm` | 0.8462 | 0.0867 | +0.0550 | −0.1292 |
| 3-D | noise | `sigma=0.35` | 0.8763 | 0.1903 | +0.1587 | −0.0991 |

### Q04 (12 held-out phantoms, 5-member bagged ensemble, seed=17)
| Mode | Mean Dice | Mean abs error (mL) | Voxel Brier | Voxel ECE | Case range cov (width) | Case PI95 cov (width) | Spearman (SD vs |err|) |
|---|---|---|---|---|---|---|---|
| 2-D | 0.9547 | 0.0670 | 0.00317 | 0.00532 | 0.00 (0.0169 mL) | 0.00 (0.0407 mL) | +0.842 |
| 3-D | 0.9644 | 0.0529 | 0.00251 | 0.00440 | 0.00 (0.0133 mL) | 0.17 (0.0316 mL) | +0.930 |

## Verification and adversarial review
- Unit tests: 21 passed (including `resample_to_spacing`, `add_noise`, hand-checkable `voxel_calibration` and `volume_interval`, and CLI smoke runs for `q03` and `q04`).
- **Interpretation (H3):** Q04 directly illustrates why voxel calibration and case-level volume intervals must be measured separately. Voxel ECE is small (`0.0044–0.0053`) and ensemble volume SD ranks case-level errors well (Spearman `+0.842` / `+0.930`), yet case-level 95% volume prediction intervals severely under-cover (`0.00` / `0.17`) because all ensemble members share systematic volumetric bias.
- **Limitations:** classical 2-D/3-D context models on synthetic digital phantoms only; no CT data, U-Net ensembles, or clinical validation.
