# Quantitative Medical Imaging

**Status:** Version 0.8.0: physical-space file adapters, PET DICOM metadata & SUVbw precondition auditor (`QMI-014`), classical and optional `[torch]` 2-D/3-D U-Net segmentation, spacing/noise sensitivity (`Q03`), ensemble and split-conformal volumetric uncertainty (`Q04`), synthetic PET partial-volume recovery (`Q05`), synthetic MRI k-space reconstruction (`Q06`) & learned-vs-DC hallucination audit (`Q07`), radiomics repeatability (`QMI-021`) & multi-scanner ComBat harmonization/leakage audit (`Q08`), prior-art contrast (`QMI-002`), and offline viewer implemented; real CT and external clinical validation remain pending.

## Quickstart: implemented synthetic pilot (v0.1.0)

Validated 3-D affine volume, deterministic sphere/ellipsoid/cuboid phantoms, physical resampling, threshold/connected-component segmentation, volume and centroid measurements, Dice and boundary-center HD95. The pilot includes an equal-Dice/different-volume-error control.

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -c requirements-lock.txt -e .
python -m unittest discover -s tests -v
qmi run q01 --profile toy --config configs/q01_toy.json --output runs/q01-toy
```

The output directory must be new; choose another path for repeat runs. It contains a run manifest, case-level CSV and metric summary. See [measured synthetic example](examples/pilot/README.md), [metrics](examples/pilot/metrics.csv) and [provenance](examples/pilot/run.json). 24 digital phantom configurations, 74 case/method rows, 5 aggregate rows. Exact matched-Dice fixtures have signed volume errors −0.008 and +0.012 mL, in the toy setting.

Local source tests, wheel build and installed CLI reproduction passed on Python 3.12; Ruff was unavailable locally; the v0.1.0 hosted CI completed successfully. Synthetic pilot only, not patient care or a claim of research novelty. The [backlog](BACKLOG.md) tracks incomplete scope.

## Phase 2: geometry ingestion and learned segmentation

```bash
python -m pip install -c requirements-lock.txt -e ".[imaging]"
qmi run segment --profile toy --output runs/segment-toy
```

The offline comparison trains independent 2-D and 3-D context logistic classifiers on entire synthetic volumes (9 train, 3 validation, 3 held-out test). Uses the same native grids, voxel intensity, physical-scale local mean/standard deviation and fixed decision threshold. **These are classical baselines, not U-Nets.** The [measured results](examples/phase2/metrics.csv) record three held-out phantoms per method: mean Dice 0.971 (2-D) and 0.975 (3-D), mean absolute volume error 0.0370 and 0.0317 mL respectively. This tiny synthetic comparison does not establish superiority or clinical accuracy.

For authorized NIfTI pairs, adapt [the manifest template](configs/dataset_manifest.example.json), keep paths relative to the manifest directory, verify source/terms and file SHA256 digests, and use:
```bash
qmi run segment --manifest /path/to/manifest.json --output runs/local-segment
```
The loader rejects missing/unknown physical units, contradictory qform/sform, mismatched grids, mixed groups, cross-split duplicate image hashes, and unsupported irregular CT series. NIfTI geometry converts declared metres/microns to mm. The DICOM adapter `qmi.io.load_ct_series` supports only uncompressed classic CT with explicit HU, parallel regularly spaced slices and a single series/frame, applying rescale slope/intercept and converting DICOM LPS coordinates to RAS. Other DICOM forms are rejected. Pilot NIfTI volume loading is streamed by case with a 20-million-voxel input budget; crop larger volumes only under a documented physical protocol. Do not upload source scans or identifiers. This is not a clinical DICOM viewer.

References: [NiBabel NIfTI documentation](https://nipy.org/nibabel/reference/nibabel.nifti1.html), [DICOM image plane specification](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.7.6.2.html), [pydicom rescaling](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.pixels.apply_rescale.html). Actual CT data rights, detailed prior-art method comparison, U-Net training, group-level uncertainty and external validation remain unresolved.


## Mission
Build reproducible algorithms and evaluation pipelines that preserve and quantify physically and biologically meaningful information in medical images. Study the relationships between acquisition/reconstruction, preprocessing, segmentation, image-derived measurements and uncertainty. The objective is accurate scientific measurement with explicit units and error analysis, not diagnosis or automated treatment planning.

## Core research objectives
1. Establish geometry-aware 2D/3D loading, normalization and preprocessing with traceable image metadata.
2. Compare segmentation models and classical reference methods using both overlap/surface metrics and physical measurement error.
3. Assess sensitivity of measurements to voxel spacing, resampling, noise, reconstruction parameters and segmentation uncertainty.
4. Validate quantitative methods against computational and physical phantoms with known dimensions or activity when metadata permits.
5. Compare reconstruction algorithms on appropriately acquired raw data or a documented synthetic forward model; quantify image fidelity and downstream measurement bias.
6. Investigate reproducibility across scanners, acquisitions and sites, and report limitations.

## Scope
- V0: procedural geometric phantoms and one 3D CT segmentation target. Volume in mL, dimensions in mm, and image intensity in appropriate units.
- V1: 2D-versus-3D segmentation, uncertainty propagation, robustness to image transformations.
- V2: quantitative PET phantom analysis and harmonization, conditional on required calibration/activity metadata.
- V3: MRI reconstruction using simulated k-space and authorized raw data; CT forward-model and reconstruction research as a separate experiment.
- V4: radiomics repeatability, PET/SPECT methods where suitable data and expertise exist; clinical validation requires approved collaboration. Patient-specific dosimetry or medical recommendations are out of scope.

## Research hypotheses (unverified)
- H1: models with similar Dice scores can differ materially in volumetric bias and boundary errors.
- H2: physical-space-aware preprocessing reduces resampling-related measurement variation compared with untracked voxel-space processing.
- H3: uncertainty from model ensembles correlates with some measurement errors, but calibration must be measured.
- H4: PET partial-volume and reconstruction effects alter measured sphere contrast and recovery; controlled phantom analysis can isolate part of the error.
- H5: reconstruction metrics such as SSIM alone are insufficient to characterize downstream quantitative measurements.

## Data sources and selection
| Source | Research purpose | Conditions |
|---|---|---|
| Synthetic spheres, ellipsoids, shapes and digital phantoms | Known geometry, noise, ground truth, unit tests | Document discretization and analytic versus rasterized truth |
| Medical Segmentation Decathlon Task09 Spleen | Primary 3D CT segmentation and volume experiment | Download through official source; use labeled training cases for grouped train/validation/test partitions |
| MSD Task03 Liver, optional | More demanding organ/tumor segmentation | Independent experiment with separately specified labels/task metrics; do not merge label definitions |
| TCIA QIN-PET-PHANTOM | Physical PET phantom measurement | Examine calibration, metadata, reconstruction IDs, phantom truth and license; no clinical cohort inference |
| fastMRI, optional | Raw MRI k-space reconstruction | Access application, agreement and publication restrictions; start with synthetic k-space if unavailable |

Store manifests and citation metadata, not restricted images or patient identifiers. Preserve original affine/orientation, spacing, intensity units and conversion provenance.

## Methods
- Ingestion: NIfTI and DICOM adapters; validate orientation, spacing, finite values and label/image alignment. CT rescale slope/intercept where required, never assume every pixel value is HU. PET ensure valid radiopharmaceutical, activity units, timing and normalization metadata before SUV analysis; otherwise report native units and missingness.
- Preprocessing: physical-coordinate transforms, modality-specific intensity normalization, nearest-neighbor resampling for masks and interpolation for images; fit learned transforms on training only.
- Segmentation: threshold/connected-components phantom control, slice-wise 2D U-Net, patch-based 3D U-Net; later compare a documented nnU-Net-style baseline. Keep comparisons within compute budget and use comparable splits.
- Quantification: voxel-volume weighted volume, centroid in physical coordinates, dimensions, surface distance and ROI summary statistics. Record mask provenance, unit conversions and uncertainty.
- Reconstruction: zero-filled FFT and simple iterative regularized baselines on simulated Cartesian k-space; optional learning-based U-Net/unrolled methods with data-consistency comparison. Do not treat MRI reconstructed magnitudes as quantitative physical concentrations.
- PET: native activity/contrast measurements, recovery coefficients where true inputs are available, repeat processing across reconstructions, partial-volume error by phantom sphere size. No medical-dose calculation.

## Planned architecture
```
manifest -> geometry-aware loading -> preprocessing + split
 -> segmentation or reconstruction -> prediction + physical-space restoration
 -> measurement + uncertainty -> phantom/held-out validation -> tables/report
```
Packages: `io`, `geometry`, `phantoms`, `preprocessing`, `segmentation`, `reconstruction`, `quantification`, `evaluation`, `reporting`. Candidate libraries: NumPy, SciPy, pandas, nibabel, pydicom, SimpleITK, PyTorch, MONAI and scikit-image; pin versions after compatibility checks. Keep CPU phantom tests and small patch training feasible on modest hardware; larger data experiments optional.

## Deliverables and success criteria
- Synthetic tests for known volumes, anisotropic spacing, orientation, empty/invalid masks and round-trip conversion.
- A fixed patient/case split and baseline report on held-out labeled CT cases, with Dice, surface distances in mm, and volume error in physical units.
- Per-case errors, uncertainty, visuals, failures, comparison of 2D and 3D methods, compute and preprocessing provenance.
- A phantom measurement/reconstruction report where available metadata supports the metric; otherwise mark results unavailable.
- Fully recorded config, seed, package environment, dataset version/checksums, test outputs and methodology; no quantified claims before execution.

Read the [research protocol](RESEARCH_PROTOCOL.md) and [implementation backlog](BACKLOG.md). Research software only, not for patient care.

### Fixed-data repeatability study

Run `qmi run repeat --output runs/repeat` for three training seeds and fixed synthetic data, or pass `--manifest /path/to/manifest.json` to repeat on an authorized local NIfTI manifest. See [phase 3 plan](experiments/phase3.md) and [measured results](examples/phase3/README.md). Seed SD is descriptive, not a patient-level confidence interval.

### Public dataset acquisition

See [Phase 4 dataset workflow](experiments/phase4.md) for official sources, checksums, commands and limitations.

### Spacing/noise sensitivity (Q03) and ensemble uncertainty (Q04)

Run `qmi run q03 --output runs/q03-toy` for physical spacing and noise perturbation sensitivity (with native-grid mask restoration), and `qmi run q04 --output runs/q04-toy` for bagged ensemble volumetric uncertainty reporting voxel calibration and case-level interval coverage separately. Both accept `--manifest /path/to/manifest.json`. See [Phase 5 plan and measured results](experiments/phase5_q03_q04.md).

### Synthetic MRI reconstruction baselines (Q06)

Run `qmi run q06 --output runs/q06-toy` for centered unitary Cartesian k-space forward/inverse operators and zero-filled FFT vs. TV-regularized reconstruction baselines reporting NMSE, SSIM, k-space data consistency, and focal-lesion ROI bias separately. See [Phase 6 plan and measured results](experiments/phase6_q06_mri.md) and [BENCHMARK_CARD.md](BENCHMARK_CARD.md). Reconstructed magnitudes are arbitrary intensity units, not physical concentrations.

### Conformal volumetric intervals (Q04) and synthetic PET partial-volume recovery (Q05)

`qmi run q04` now calibrates split-conformal volumetric intervals (`conformal_abs`, `conformal_bc`, `conformal_adaptive`) strictly on the validation split alongside raw ensemble intervals. Run `qmi run q05 --output runs/q05-pet` for synthetic NEMA-like PET sphere partial-volume recovery across paired PSF reconstructions. See [Phase 7 plan and measured results](experiments/phase7_conformal_pet.md).

### Offline research viewer

Generate a self-contained HTML viewer from completed runs:
```bash
qmi view --runs runs/q04-conformal runs/q05-pet runs/q06-toy --output runs/viewer.html
```

### Optional `[torch]` 2-D & patch 3-D U-Net baselines (`QMI-009`–`011`)

Install PyTorch via `pip install -e ".[torch]"` and pass `--backend unet` (or `--backend auto`, or `--backend unet --allow-fallback` to record an explicit fallback to classical context models when PyTorch is absent):
```bash
qmi run segment --backend auto --output runs/segment-auto
```

## License

[MIT](LICENSE)
