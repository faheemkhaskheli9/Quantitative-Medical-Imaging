# Phase 3: fixed-data repeated training pilot

Backlog: QMI-009–011 (partial engineering acceptance only).

## Predeclared plan
1. Freeze the existing synthetic train/validation/test data and perturbation realizations.
2. Run three distinct training seeds; retain each child run manifest and metric/case table.
3. Compare classical 3D minus 2D native-grid context segmenters on fixed phantom cases using Dice and signed/absolute volume error; repeat training voxel subsampling seeds.
4. Export seed-level rows, descriptive mean, sample SD, range and valid count; compare matched conditions within each seed before summarizing.
5. Test duplicate seeds, missing/mismatched conditions and undefined endpoints. Retain all results, including negative ones.

Prior-art anchor: [existing literature review source](https://papers.miccai.org/miccai-2026-sat/UNSURE2026_058.html); see the repository's LITERATURE_REVIEW.md for context. This is a repeatability engineering extension, not a verified novel medical method or new full-text review.

## Adversarial review
A fixed held-out dataset across training seeds is not independent population sampling. SD quantifies observed training-run variability only, not a patient confidence interval. No pooling case-seed rows as independent observations. Three seeds are exploratory; no significance tests or clinical conclusions. Keep methods and conditions separate; undefined metrics remain missing with explicit valid counts. No authorized medical datasets are available in this execution, and actual data terms/grouping audit and external validation remain open. This does not complete M0/M1.

## Executed results

6 seed-level and 9 descriptive/contrast metric rows on three held-out volumes. 3D minus 2D mean Dice +0.00419 (SD 0.00101); mean absolute volume error difference −0.00544 mL. Classical models only; limited fixed phantom sample.

Tests: 11 passed, 3 optional imaging tests skipped. See [example evidence](../examples/phase3/README.md).

Next: validate optional imaging adapters in CI; audit/access official MSD spleen data, then implement memory-bounded 2D and 3D U-Net baselines.
