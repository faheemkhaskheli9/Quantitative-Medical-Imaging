# Changelog

All notable changes to `quantitative-medical-imaging` are documented in this file.
This repository is research software only and is not validated for clinical care.

## [0.8.0] - 2027-01-02

### Added
- `Q08` multi-scanner radiomics harmonization and train/test leakage audit (`qmi run q08`, `src/qmi/harmonization.py`) comparing `unharmonized`, `train_only_zscore`, empirical-Bayes `train_only_combat` (`ComBatHarmonizer`), and intentionally leaky `leaky_full_cohort_combat` (negative control) across 3 simulated scanners (#18).

## [0.7.0] - 2027-01-02

### Added
- `Q07` learned vs. data-consistent MRI reconstruction and lesion-erasure/hallucination audit (`qmi run q07`, `src/qmi/q07_reconstruction.py`) comparing `zero_filled`, `tv_dc`, unconstrained `learned_prior` (no k-space DC), and `learned_prior_dc` (with hard k-space DC) across in-distribution and OOD focal-lesion phantoms (#16).

## [0.6.0] - 2027-01-02

### Added
- `QMI-021` quantitative radiomics repeatability and discretization/mask sensitivity benchmark (`qmi run radiomics`, `src/qmi/radiomics.py`) computing first-order + 3-D GLCM texture features across `fixed_bin_width` vs. `fixed_bin_count`, coarse bin width, and 1-voxel mask erosion with phantom-grouped `ICC(2,1)` and within-phantom CV (#14).

## [0.5.0] - 2027-01-02

### Added
- `QMI-014` PET DICOM metadata, unit-safety, and SUVbw precondition auditor (`src/qmi/pet_dicom.py`: `audit_pet_headers`, `load_pet_series` with LPS → RAS conversion and strict flagging of unsupported SUV preconditions) (#12).

## [0.4.0] - 2027-01-02

### Added
- Optional `[torch]` 2-D and patch-based 3-D U-Net baselines (`src/qmi/unet.py`, `QMI-009`–`010`) with pure-NumPy 3-D patch/2-D slice reconstruction helpers and `--backend {classical,unet,auto}` + `--allow-fallback` CLI flags (#10).
- Full-method prior-art contrast table (`QMI-002` closed for the synthetic/local suite) in `LITERATURE_REVIEW.md` and updated `BENCHMARK_CARD.md` (#9).

## [0.3.0] - 2027-01-02

### Added
- Zero-dependency offline HTML research viewer (`qmi view`) with non-clinical / not-a-DICOM-viewer banner, provenance, limitations, physical-unit tables, and failure/uncovered/high-error filtering (#7).
- Validation-calibrated split-conformal volumetric intervals (`conformal_abs`, `conformal_bc`, `conformal_adaptive`) in `Q04` and synthetic PET partial-volume recovery benchmark (`qmi run q05`) (#6).
- `Q06` synthetic MRI Cartesian k-space operators and reconstruction baselines (`qmi run q06`, `QMI-016`–`017`) (#3).
- `Q03` spacing/noise sensitivity (`qmi run q03`, `QMI-012`) and `Q04` bagged ensemble volumetric uncertainty & voxel calibration (`qmi run q04`, `QMI-013`) (#2).
- `BENCHMARK_CARD.md` (`QMI-018`) summarizing benchmark suite, failure modes, and limitations (#4).
- Verified local `--manifest` support in `qmi run repeat` (#1).
- MIT License (#5).
- Wheel build and installed-CLI verification step in GitHub Actions CI.

## [0.2.0] - 2026-04-01

### Added
- Pinned public dataset acquisition and SHA-256 verification (`qmi data acquire` / `verify`).
- Fixed-data multi-seed repeatability evaluation (`qmi run repeat`).
- Physical-space NIfTI/DICOM ingestion and 2-D versus 3-D context segmentation pilot (`qmi run segment`).

## [0.1.0] - 2026-03-01

### Added
- Initial geometry-aware synthetic quantitative imaging pilot (`qmi run q01`).
- Research governance documents (`RESEARCH_PLAN.md`, `LITERATURE_REVIEW.md`, `IMPLEMENTATION_BLUEPRINT.md`, `BACKLOG.md`).
