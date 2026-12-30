# Phase 3 reproducibility artifacts

Generated locally with `qmi run repeat --output runs/phase3` on synthetic data only.
See [protocol](../../experiments/phase3.md) for the predeclared plan and caveats.
Child manifests reference the parent commit at execution time; their source digest identifies the tested working-tree implementation. Runtime/platform may differ on rerun. The command retains complete child metric/case tables and models (where applicable) locally; only aggregate tables and manifests are versioned here.

6 seed-level and 9 descriptive/contrast metric rows on three held-out volumes. 3D minus 2D mean Dice +0.00419 (SD 0.00101); mean absolute volume error difference −0.00544 mL. Classical models only; limited fixed phantom sample.

Tests: 11 passed, 3 optional imaging tests skipped. No clinical validation.
