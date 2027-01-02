# Phase 7 — Split-conformal volumetric intervals (Q04) and synthetic PET partial-volume recovery (Q05)

Backlog: QMI-013 (conformalized case-level intervals) and QMI-015 (Q05 synthetic PET phantom), IN PROGRESS.

## Plan
1. **Q04 split-conformal calibration (`uncertainty.py`):** calibrate finite-sample split-conformal volumetric quantiles (`alpha=0.10`, 90% target coverage) strictly on a held-out `validation` split (`n_val=19`), comparing raw ensemble PI95 against absolute-residual (`conformal_abs`), bias-corrected (`conformal_bc`), and SD-normalized adaptive (`conformal_adaptive`) intervals on held-out `test` volumes (`n_test=12`).
2. **Q05 synthetic PET partial-volume recovery (`pet.py`):** evaluate 6 NEMA-IEC-like sphere diameters (`10, 13, 17, 22, 28, 37 mm`) on a `2×2×2 mm` physical grid (`hot=20 kBq/mL`, `bg=5 kBq/mL`) under two paired 3-D Gaussian PSF reconstructions (`recon_sharp_4.5mm`, `rel_noise=0.08` vs. `recon_smooth_7.5mm`, `rel_noise=0.03`) across 3 noise repeats. Recovery coefficients are computed only when reference activity is supplied.

## Reproduce
```bash
qmi run q04 --output runs/q04-conformal
qmi run q05 --output runs/q05-pet
```

## Measured synthetic pilot results (seed=17)
### Q04 raw ensemble vs. validation-calibrated split-conformal (target coverage = 0.90)
| Mode | Raw PI95 cov (width) | `conformal_abs` cov (width) | `conformal_bc` cov (width) | `conformal_adaptive` cov (width) |
|---|---|---|---|---|
| 2-D | 0.17 (0.0343 mL) | 0.92 (0.3640 mL) | **0.92 (0.2373 mL)** | 1.00 (0.5602 mL) |
| 3-D | 0.25 (0.0302 mL) | 0.83 (0.2680 mL) | **0.83 (0.1648 mL)** | 0.92 (0.2660 mL) |

### Q05 PET partial-volume recovery (3 repeats per sphere × reconstruction)
| Diameter | `recon_sharp_4.5mm` `rc_mean` / `rc_max` / `bg_var` | `recon_smooth_7.5mm` `rc_mean` / `rc_max` / `bg_var` |
|---|---|---|
| 10.0 mm | 0.550 / 0.950 / 8.0% | 0.318 / 0.465 / 3.1% |
| 13.0 mm | 0.664 / 1.184 / 7.9% | 0.457 / 0.756 / 3.0% |
| 17.0 mm | 0.738 / 1.203 / 8.0% | 0.568 / 0.938 / 3.1% |
| 22.0 mm | 0.799 / 1.261 / 8.1% | 0.662 / 1.060 / 3.2% |
| 28.0 mm | 0.841 / 1.292 / 8.0% | 0.735 / 1.088 / 3.3% |
| 37.0 mm | 0.879 / 1.345 / 8.0% | 0.797 / 1.121 / 3.4% |

## Verification and adversarial review
- Unit tests: 27 passed (`test_conformal_pet.py` verifies exact split-conformal bias-correction/quantiles, PET partial-volume monotonicity across sphere sizes, `None` recovery when no reference is provided, and Q05 CLI smoke).
- **Interpretation (H3 & H4):** validation-calibrated split-conformal intervals correct Q04's raw ensemble under-coverage (`0.17–0.25 → 0.83–1.00`), and bias correction cuts interval width by 35–39%. Q05 isolates partial-volume underestimation (`-6.75` to `-10.23 kBq/mL` at `10 mm`) and the noise–resolution trade-off (`recon_sharp` improves `rc_mean` but introduces 8% background variability and `rc_max > 1` upward bias).
- **Limitations:** split-conformal coverage guarantees rely on exchangeability between validation and test volumes and can degrade under distribution shift; Q05 is a synthetic 3-D Gaussian PSF model, not physical TCIA QIN-PET-PHANTOM scanner data or clinical SUV/dosimetry.
