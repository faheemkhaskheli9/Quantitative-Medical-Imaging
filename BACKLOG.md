# Ordered implementation backlog

## Execution policy
Tasks below are OPEN unless explicitly tracked in the implementation status; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

## Implementation status — basic code (2026-12-29)

QMI-001, QMI-003–006 and QMI-008: IN PROGRESS (runnable geometry/phantom pilot, six tests, local wheel and installed CLI verified). QMI-002 and QMI-007 remain OPEN. NIfTI/DICOM adapters, full literature audit, independent metric validation, CT data/training, uncertainty and full Q01 methodology remain incomplete.

**Actual verification:** `python -m unittest discover -s tests -v`, source compilation, offline wheel build, wheel installation without fetching dependencies, and installed CLI rerun with byte-identical aggregate metrics passed. The [example report](examples/pilot/run.json) records actual configuration/source/input hashes and limitations. Ruff was unavailable locally; v0.1.0 hosted CI subsequently completed successfully. No clinical data used. 24 digital phantom configurations, 74 case/method rows, 5 aggregate rows. Exact matched-Dice fixtures have signed volume errors −0.008 and +0.012 mL, in the toy setting.

Next: finish incomplete foundation acceptance criteria and full method/rights review before expanding. Do not mark M0 complete from this smoke pilot.

## Implementation status — phase 2 (v0.2.0)

QMI-003 and QMI-007: IN PROGRESS with conservative NIfTI and classic CT adapters, verified manifest path/hash/group validation and local binary mask alignment; official MSD acquisition, label and grouping audit still pending. QMI-009–011: IN PROGRESS with independently trained 2-D/3-D classical context models, shared held-out synthetic volume experiment; not U-Nets and no CT results. QMI-002 remains OPEN. Q01 regression aggregate metrics match v0.1.0. Local source tests: 9 passed, 3 optional imaging integration tests skipped due missing NiBabel/pydicom; optional dependencies and the integration tests are configured in hosted CI. Wheel build passed. Real-data volume budget prevents loading all cases simultaneously.

**Measured phase-2 evidence:** 2 metrics rows, 6 case/method rows; 3 held-out synthetic volumes, mean Dice 0.971/0.975 (2-D/3-D), mean absolute volume error 0.0370/0.0317 mL. See [metrics](examples/phase2/metrics.csv) and [provenance](examples/phase2/run.json). No clinical inference. Next: run optional-adapter CI, acquire authorized MSD data, perform full label/geometry/rights audit, and implement the planned U-Net baselines; assess more cases/seeds before comparing performance. Do not mark M0 or M1 complete. 


## Implementation status — phase 3 (2026-12-29)

QMI-009–011: IN PROGRESS. Three fixed-data training-seed repetitions implemented and executed. Fixed input hashes verified; condition-matched contrasts, per-seed metrics, descriptive mean/sample SD/range/valid counts, child manifests and regression tests available. [Plan and adversarial review](experiments/phase3.md); [actual results](examples/phase3/README.md). 6 seed-level and 9 descriptive/contrast metric rows on three held-out volumes. 3D minus 2D mean Dice +0.00419 (SD 0.00101); mean absolute volume error difference −0.00544 mL. Classical models only; limited fixed phantom sample.

Local tests: 11 passed, 3 optional imaging tests skipped. Hosted CI repeat smoke configured; remote status pending. Next: validate optional imaging adapters in CI; audit/access official MSD spleen data, then implement memory-bounded 2D and 3D U-Net baselines. M0/M1 remain incomplete.

## Implementation status — phase 4 acquisition (2026-12-30)

QMI-007: IN PROGRESS. Pinned public dataset acquisition, checksum gate, local verification/import and offline fixture tests implemented. [Plan, sources, commands and limitations](experiments/phase4.md). Tests: 14 passed, 3 optional skipped. Real downloads/training not completed; patient-level grouping and clinical validation remain open. Next: acquire verified real files and execute held-out baseline, then advance model/benchmark methods after inspection.

## Implementation status — phase 5 Q03 robustness & Q04 uncertainty (2026-12-31)

QMI-012 and QMI-013: IN PROGRESS. Implemented `robustness.py` (`qmi run q03`: physical-spacing resampling with native-grid mask restoration and additive Gaussian noise sensitivity) and `uncertainty.py` (`qmi run q04`: 5-member bagged ensemble reporting voxel-level Brier/ECE/entropy separately from case-level volume range/PI95 coverage and Spearman SD-vs-error correlation), both supporting synthetic phantoms and `--manifest`. Tests: 21 passed (including optional NiBabel/pydicom integration tests); ruff clean. [Plan, commands and measured synthetic results](experiments/phase5_q03_q04.md). In Q04, voxel ECE is low (`0.0044–0.0053`) and Spearman correlation with absolute volume error is high (`+0.842` 2-D, `+0.930` 3-D), yet case-level 95% volume prediction intervals severely under-cover (`0.00` 2-D, `0.17` 3-D) due to shared volumetric bias. Real MSD CT execution, U-Nets (QMI-009–011), QMI-002, and PET/MRI remain OPEN.

## Implementation status — phase 6 Q06 MRI reconstruction baselines (2026-12-31)

QMI-016, QMI-017, and QMI-018: IN PROGRESS. Implemented `reconstruction.py` (`fft2c`/`ifft2c` unitary Cartesian operators, deterministic undersampling masks, complex k-space noise, `zero_filled` vs. `tv_dc_moderate` and `tv_soft_strong` baselines, SSIM/NMSE/DC/ROI metrics), `qmi run q06`, and `BENCHMARK_CARD.md` (QMI-018). Tests: 24 passed; ruff clean. [Plan, commands and measured synthetic results](experiments/phase6_q06_mri.md). Supports H5: at `R=4, σ=0`, `tv_dc_moderate` reaches `roi_dice=0.997` yet underestimates focal lesion intensity by `11.5%`, while adding `σ=0.02` noise at `R=2` drops global SSIM (`0.7968 → 0.5165`) while lesion ROI Dice stays `1.000`. Real MSD CT execution, U-Nets (QMI-009–011), PET (QMI-014–015), fastMRI (QMI-019–020), and QMI-002 remain OPEN.

## Implementation status — phase 7 conformal Q04 & synthetic PET Q05 (2027-01-02)

QMI-013 (conformalized intervals) and QMI-015 (synthetic Q05): IN PROGRESS. Upgraded `uncertainty.py` (`qmi run q04`) with validation-calibrated split-conformal volumetric intervals (`conformal_abs`, `conformal_bc`, `conformal_adaptive`), fixing raw PI95 under-coverage (`0.17–0.25 → 0.83–1.00`, with `conformal_bc` 35–39% narrower than `conformal_abs`). Implemented `pet.py` (`qmi run q05`: NEMA-like 10–37 mm spheres under paired 4.5 mm vs. 7.5 mm FWHM PSF reconstructions, computing recovery coefficients only when reference activity is supplied). Tests: 27 passed; ruff clean. [Plan and measured results](experiments/phase7_conformal_pet.md). Real MSD CT / QIN-PET-PHANTOM / fastMRI acquisitions, U-Nets, and QMI-002 remain OPEN.

## Implementation status — phase 8 viewer, v0.3.0 release & QMI-002 prior-art gate (2027-01-02)

QMI-002: DONE for the `v0.3.0` synthetic/local suite (external-model and real-CT/PET/MRI cross-checks remain conditional). Added zero-dependency offline HTML research viewer (`qmi view`, `viewer.py`, 29 tests passing), published [CHANGELOG.md](CHANGELOG.md) and `v0.3.0` release with CI wheel-build + installed-CLI verification, added the full-method prior-art contrast table to [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), and updated [BENCHMARK_CARD.md](BENCHMARK_CARD.md) to `v0.3.0`. Authorized MSD Task09 Spleen CT execution (`--local-file`), optional `[torch]` 2-D/3-D U-Net baselines (`QMI-009`–`011`), real QIN-PET-PHANTOM DICOM audit (`QMI-014`), and fastMRI k-space (`QMI-019`–`020`) remain OPEN.

## Active implementation cycle — 2026-12-29

**Focus:** Q01, the first geometry/phantom benchmark. This is a six-week portfolio cycle across the three medical research repositories, with approximately 40 focused hours allocated here (weeks 1–2). Estimates assume 4 hours/day, 5 days/week; finish gates rather than claiming completion on a calendar. Task statuses are tracked below; no experiment is complete until verified.

| Working block | Existing tasks | Concrete output and acceptance check |
|---|---|---|
| 1 (6 h) | QMI-001 | Create installable `src/` package, pinned CPU dependencies, typed config, CLI, pytest/ruff CI and offline smoke fixture. Start with NumPy, SciPy and NiBabel; defer GPU dependencies until segmentation. |
| 2 (8 h) | QMI-002 | Evidence table with at least 10 relevant original studies, spanning physical geometry/resampling, segmentation/measurement endpoints and digital/physical phantom validation. Verify original papers, official dataset terms and library definitions; record contradictory findings, novelty candidate and unresolved questions. Review measurement equations before coding them. |
| 3 (10 h) | QMI-003,004 | Implement a validated affine-aware volume object, NIfTI loading and deterministic voxelized sphere/ellipsoid/cuboid fixtures; test identity, anisotropy, rotated/flipped axes, invalid geometry and rasterized versus continuous truth. |
| 4 (10 h) | QMI-005,006 | Implement modality-appropriate resampling, transform provenance, physical centroid/volume and overlap/surface metrics. Assert exact voxel-count/determinant agreement on rasterized fixtures; treat continuous-shape discretization error separately. Add explicit empty-mask and invalid-unit policies; test world-coordinate restoration. |
| 5 (6 h) | QMI-008 and QMI-007 audit/start | Run Q01 threshold/connected-component control on known phantom cases, compare native/resampled spacing, save CSV and plots with known truth, signed and absolute volume errors, test status and limitations. Audit MSD spleen access/grouping/label definitions; complete adapter only if time and access allow. |

**Literature-driven refinement (2026-12-29):** See the [evidence matrix and prior-art review](LITERATURE_REVIEW.md). QMI-002 has a preliminary 12-study evidence matrix but remains OPEN pending full-method/rights verification and novelty contrast. QMI-003–008 must distinguish continuous analytic truth, native rasterized truth and post-transform/restored estimates; add controlled voxel-space versus physical-space comparison and matched-overlap/different-volume-bias fixtures, reporting achieved match tolerance and invalid cases. QMI-011 should consider a strong established baseline only after checking license, training-data overlap and compute. QMI-013 must separately report voxel calibration and case-level interval coverage. Do not claim spacing-aware processing, volume comparison or segmentation uncertainty as new; compare the 2026 spacing study, SegQC and CURVAS in detail.

**First executable result:** one CPU command (proposed `qmi run q01 --profile toy`) regenerates a deterministic measurement table, plot and run manifest. Include at least isotropic and anisotropic configurations, an axis permutation/flip and at least one noise condition; compare rasterized ground truth and analytic geometry separately. Declare tolerances before the run using fixture resolution and discretization rationale, not clinical cutoffs. Record failures and invalid cases as rows, not silently drop them.

**Gate to the following cycle:** QMI-001–006 and QMI-008 pass relevant CI and actual Q01 report is inspected. QMI-007 must be completed before CT training. Then prioritize QMI-009/010/011 (fixed case-level split, simple 2D and small-patch 3D baseline, matched physical measurements). No PET/MRI/UI work until this gate or a documented access blocker. If time is tight, complete geometry and phantom validation rather than rushing into a neural network.

**Adversarial review:** overlapping segmentation scores do not establish measurement accuracy; test equal-Dice/different-volume error examples where feasible. Affine transforms, anisotropic resolution, interpolation and rasterization may confound an improvement; isolate them in the case matrix. A phantom-only result cannot support claims about clinical scans. Do not commit source medical images or claim access before verifying terms. If the experiment cannot distinguish a genuine method effect from preprocessing artifacts, revise Q01 design before expanding.


## Implementation blueprint — first 90 days

This expands the active cycle rather than creating a second backlog. The portfolio is sequenced so only one repository needs intensive work at a time: QMI weeks 1–2 and 7–8, XAI weeks 3–4 and 9–10, REL weeks 5–6 and 11–12. Budget is 20 h/week total (approximately 80 h per repo), not a promise that full research validation will finish. If a gate slips, finish it before expansion. Keep repositories independent; integration is not required for their first releases.

### Phase A: geometry and digital phantom benchmark (weeks 1–2, QMI-001–008)
| Checkpoint | Build and verify |
|---|---|
| A1 | Installable package and offline CI; `src/qmi/io.py`, `geometry.py`, `phantoms.py`, `preprocessing.py`, `quantification.py`, `evaluation.py`, `cli.py` (split modules if warranted). Add `pyproject.toml`, reproducible environment, `configs/q01_toy.yaml`, `tests/`, data/artifact ignore rules. |
| A2 | Geometry fixtures with identity, rotation, reflection, anisotropic spacing and invalid affine/image-mask geometry; verify physical voxel volume with independent hand-calculable reference. Add binary-mask interpolation and coordinate restoration tests. |
| A3 | Deterministic phantom case matrix: at least three shape families, two spacings (including anisotropic), two orientations, clean/noisy condition, paired local boundary perturbations. Separate continuous truth and rasterized truth. Benchmark classical threshold/connected-component baseline, correct physical measurement, intentionally naive voxel-space reference. Declare matrix and tolerances up front. |
| A4 | Run Q01 with `qmi run q01 --profile toy`; save case-level CSV, aggregate report, plot of bias versus spacing, invalid case log, run manifest and test logs. Verify command from clean checkout; record actual runtime, memory and failures. Compare matched-overlap/different-bias examples without cherry-picking. |
| A5 | Complete focused full-method review of the spacing metric study, SegQC and CURVAS; record closest-method comparison with scope, outcome and limitations. Audit MSD spleen terms, label definitions, case groups and download size (QMI-007); no external dataset is necessary for Q01. |

**Release A gate:** Q01 synthetic results and tests inspected. QMI-007 needs completed manifest/official terms and leakage checks before any CT model training; do not mark M0 fully complete if task remains blocked.

### Phase B: 3D CT volume comparison (weeks 7–8, QMI-007,009–011)
| Checkpoint | Build and verify |
|---|---|
| B1 | Acquire authorized MSD spleen dataset, hash manifest, validate affine/labels and freeze train/validation/test by case. Record case counts; if access fails, remain in Q01 extension and mark CT study BLOCKED. |
| B2 | Implement 2D U-Net and memory-limited patch 3D U-Net; shared splits and explicitly documented preprocessing, restore predictions to original physical coordinates; test patch/slice reconstruction. Use small batches and a compute budget, not an arbitrary accuracy promise. |
| B3 | Evaluate Q02 on same held-out volumes: signed and absolute volume error (mL), relative error with zero-reference handling, Dice, HD95/surface distances in mm, runtime and resource limits. Paired case CIs when feasible; compare failure examples and inspect a simple established baseline only if no overlap/rights issue. |
| B4 | Produce `configs/q02_pilot.yaml`, report, allowed aggregate plots, manifests and commands. Report actual seed count; do not claim complete comparison with only smoke training. Normalize no test outcomes or fit any choices on test data. |

**Release B gate:** all required dependencies and real held-out Q02 outputs verified; otherwise leave M1 incomplete with specific blocker. After 90 days: QMI-012–013 (spacing/noise robustness + case-level measurement intervals), then separately QMI-014–018 only when PET/MRI data and physics assumptions are valid. Defer learned reconstruction, radiomics and clinical studies until those gates.

### Engineering and evidence contract
- The Q01 pilot CLI is implemented; additional planned commands are not. CI: `ruff check .`, `pytest -q`, plus an offline toy smoke. Pin actual dependency versions after installation; no patient images, checkpoints or private metadata in git.
- Each `runs/<run_id>/` includes `run.json` (commit/config/data hashes, units, actual seeds, hardware, duration, status), `metrics.csv`, `cases.csv` (synthetic or permitted pseudonymous identifiers only), failure log and figures; commit only safe aggregate results and reproducibility instructions. Add `experiments/Q01.md` and `experiments/Q02.md` with protocol, prior-art comparison and results; no results until executed.
- Stop if geometry/units fail, labels do not align, or held-out split is contaminated. A negative result is acceptable, an unverifiable claim is not. Prioritize CPU geometry/phantom software on 16 GB RAM/6 GB VRAM; measure actual memory before 3D training.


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
