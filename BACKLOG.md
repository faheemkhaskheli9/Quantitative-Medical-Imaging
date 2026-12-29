# Ordered implementation backlog

## Execution policy
All tasks below are open; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

## P0 — physically correct measurement and segmentation
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| QMI-001 | Python project, CLI, configuration, dependencies and CI | — | Clean install, CPU tests, lint, no dataset/model weight commits, smoke command |
| QMI-002 | Literature review | — | At least 10 original studies on quantitative measurement, segmentation, reconstruction/phantoms; compare metrics and evidence gaps |
| QMI-003 | Geometry-aware volume model and I/O | QMI-001 | NIfTI adapter, finite/valid affine and spacing, image-mask alignment, error on invalid units; test with synthetic files |
| QMI-004 | Analytic phantom generator | QMI-003 | Spheres/ellipsoids/cuboids with known physical truth, reproducible rasterization, varied spacing/orientation/noise |
| QMI-005 | Resampling and transformation provenance | QMI-003,004 | Image/label-specific interpolation, world-coordinate round trip, orientation/crop/restore tested |
| QMI-006 | Physical measurement and metrics | QMI-004,005 | Volume mL, bias, centroid mm, Dice and HD95 with empty cases; known phantom values verified |
| QMI-007 | Dataset manifest and MSD spleen adapter | QMI-003 | Official source/terms/labels/version, fixed labeled-case split, no within-volume leakage; fail on mismatches |
| QMI-008 | Classical phantom segmentation | QMI-004,006 | Threshold/connected component and known truth controls, actual phantom result report (Q01) |
| QMI-009 | 2D U-Net baseline | QMI-007 | Slice aggregation by volume, fixed train/val/test split, deterministic config, training/test smoke run |
| QMI-010 | Patch-based 3D U-Net baseline | QMI-007 | Modest-memory patch training, full-volume restored mask, reproducible infer/evaluate pipeline |
| QMI-011 | Comparison Q02 | QMI-002,006,009,010 | Paired per-volume Dice, surface and volume errors, CIs, failure examples and runtime, locked test split |

## P1 — robustness, PET and reconstruction
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| QMI-012 | Spacing/noise perturbation study Q03 | QMI-005,011 | Multiple physical spacings and severities, paired volume error, valid label transforms, sensitivity report |
| QMI-013 | Ensemble and measurement uncertainty Q04 | QMI-011 | Multiple models or documented alternative, interval coverage/width and failure analysis; no unvalidated confidence claims |
| QMI-014 | PET/DICOM metadata and license audit | QMI-003 | QIN phantom source/reference, units, geometry, calibration/reconstruction groups documented; unsupported metrics flagged |
| QMI-015 | Phantom ROI and contrast/recovery Q05 | QMI-006,014 | Correct physical ROI, compare paired reconstructions/sphere size, use recovery only with reference; uncertainty and failed cases |
| QMI-016 | Synthetic MRI forward and inverse operators | QMI-004 | Fourier and masking fixtures, round-trip/full sampling test, defined noise/acceleration and magnitude scaling |
| QMI-017 | Reconstruction baselines Q06 | QMI-016 | Zero-filled FFT and regularized method, fixed masks, NMSE/SSIM/ROI errors and data-consistency tests |
| QMI-018 | Research report + benchmark card | QMI-011,012,013,015,017 | Per-case quantitative bias, phantom limits, configs, commands, resource notes, source citations, CLAIM checks |

## P2 — expansion contingent on data and research merit
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| QMI-019 | Acquire optional fastMRI access | QMI-017 | Agreement/permission documented, exam-level split, store locally, terms-compliant outputs; block if unavailable |
| QMI-020 | Learned and data-consistent reconstruction Q07 | QMI-019 | Compare fixed acquisition masks, zero-fill/regularized/learned models, volume-level metrics and downstream ROI analysis |
| QMI-021 | Optional radiomics/repeatability | QMI-018 + suitable repeat scans | Feature/measurement specification, reproducibility under discretization/mask changes, repeatability metrics and limitations |
| QMI-022 | Additional CT/MRI/SPECT/PET studies | QMI-018 + valid dataset | Separate modality protocol and calibrated physics assumptions; no dose/treatment outputs |
| QMI-023 | External validation and quantitative imaging manuscript | QMI-018 + approved independent data | Independent evidence where possible, paired uncertainty, failure analysis and peer critique; only measured findings |

## Milestone gates
M0 = 001–008 (geometry and phantom truth); M1 = 009–011 (first 3D CT study); M2 = 012–018 (quality/robustness and distinct phantom/reconstruction studies); M3 = approved expansion. With limited compute prioritize small phantoms, then modest CT patches rather than training a large model immediately.
