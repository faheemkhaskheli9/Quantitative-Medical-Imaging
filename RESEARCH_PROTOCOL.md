# Quantitative imaging research protocol (draft)

## Study design
Primary initial question: does physically correct 3D processing and segmentation improve volume measurement and reduce systematic bias relative to a voxel-space/slice-based baseline? Secondary: uncertainty and changes in spacing/reconstruction may alter derived measurements. Treat each modality and acquisition problem separately.

## Data and geometry
- Build digital phantoms: spheres, ellipsoids, cuboids, touching structures; specify size in mm, origin, rotation, spacing, signal/background and noise. Distinguish analytic continuous truth from rasterized masks at chosen resolution. Vary anisotropy and orientation; use known transforms and expected units.
- CT primary: labeled Medical Segmentation Decathlon Task09 Spleen. Version downloaded source, terms, label definitions, image headers and per-case IDs. Split labeled training cases by subject/case before training, preserving distinct validation and held-out evaluation. Do not use benchmark unlabeled test data as labeled evidence; do not leak slices from a volume across subsets.
- PET: QIN-PET-PHANTOM data. Audit DICOM activity units, acquisition/reconstruction grouping, decay and normalization information, geometry, metadata for reference activity and sphere size. Only calculate SUV or activity recovery when the required metadata/calibration and definitions are supported. Otherwise quantify relative contrast/native values and state exclusions. Treat repeat reconstructions as paired observations, not independent subjects.
- MRI: begin with synthetic image and Cartesian Fourier sampling with a deterministic mask. Later fastMRI raw data only after access approval and review of restrictions; split by exam/volume, never by independent slices. Record acquisition, coils, mask, acceleration, normalization and data-consistency choice. Separate true undersampled acquired and retrospectively masked data.
- PHI controls: never publish restricted images, metadata, source identifiers, private scans or protected weights. Derive approved aggregate summaries; document license, required citations and permission for visualization.

## Experiments
| ID | Experiment | Primary outcome | Additional outcomes |
|---|---|---|---|
| Q01 | Ground truth phantom volumes and anisotropic resampling | Absolute volume error (mL) | Centroid error (mm), affine/spacing checks, rasterization error |
| Q02 | Classical phantom control and CT 2D U-Net vs 3D U-Net | Absolute per-volume error (mL) | Signed bias, Dice, HD95 (mm), surface Dice at stated tolerance, runtime |
| Q03 | Native vs target spacing and noise/reconstruction-like perturbations | Change in volume error | Overlap and surface metrics, interpolation effects, per-case variation |
| Q04 | Single model vs ensemble/uncertainty propagation | Coverage of empirical measurement interval | Interval width, error association, segmentation variation; no claim of calibration without testing |
| Q05 | PET sphere contrast and recovery across scans | Recovery coefficient only when true reference is available | Sphere size dependence, contrast, noise, native units, repeatability, uncertainty |
| Q06 | Synthetic masked FFT vs zero-fill, iterative regularization, optional learned reconstruction | NMSE/SSIM on correct magnitude reference | PSNR with specified range, data-consistency residual, downstream ROI error |
| Q07 | Authorized fastMRI reconstruction transfer | Locked challenge-compatible metric as specified by dataset | Volume-level intervals, acquisition stratification, artifacts and computation |
| Q08 | Optional repeatability / radiomics | Predeclared measurement/feature repeatability | ICC variant, CV, Bland–Altman, sensitivity to discretization and segmentation; only valid repeated scans |

## Quantitative definitions and QA
- Image volume = number of masked voxels times physical voxel volume / 1000 for mL when voxel volume is in mm³. Derive voxel volume from verified geometry (e.g. absolute determinant of affine spatial transform). For irregular slice geometry, require correct volume integration or reject with clear error. No hard-coded spacing. Use nearest-neighbor interpolation for masks and document image interpolation, orientation and crop/restore.
- Geometry checks: positive finite spacing; finite invertible affine; expected dimension/layout; matching image-mask world extent; transformation round trip; label integer membership. Explicitly test axis permutations, flips, anisotropy, empty masks, single voxels and malformed metadata.
- Volume bias = estimated minus reference with sign, absolute and relative error reported; relative undefined for zero-sized reference and must be flagged, not silently divided. Dice/HD95 handling of empty structures and surface distance units declared. Surface tolerance chosen before evaluation based on task and measurement resolution, not claimed clinical threshold.
- Quantification: specify ROI and background, data units, mask and transformation provenance; use original physical space after inverse transform. Report sensitivity to segmentation and partial-volume effects.
- PET recovery example: measured sphere activity concentration / agreed true concentration for a defined ROI statistic only when required reference and units match. Different reconstruction/measurement definitions are distinct outcomes. No patient-specific activity or dose recommendation.
- Reconstruction: normalized mean squared error, structural similarity and PSNR with common scaling/range; data consistency compares forward projection on acquired samples. Record ground truth/reference, complex handling, coil combination, mask and magnitude normalization. Check round trip on synthetic fully sampled data. For CT reconstruction extension, use independently defined calibrated forward model and reference; state simulation assumptions.
- Statistics: paired per-case comparisons, cluster bootstrap by volume/phantom/scan group, signed bias and limits of agreement where appropriate, uncertainty intervals and sample-level plots. Use repeated seeds and predeclare primary metrics/sample-size rationale; identify exploratory and underpowered findings. Avoid treating slices/voxels as independent patients.

## Engineering plan
Dataset/volume object includes image tensor, affine, spacing, orientation, modality, intensity units, metadata completeness and group ID. Segmentation outputs label/probability maps with source coordinate transform. Reconstruction inputs include measured data, sampling operator and optional coil maps; output has reconstruction provenance. Quantifier returns metric, unit, ROI version, validity, reason and reference. All run files include commit, config/data/split hash, model/preprocess version, seed, hardware, peak memory if measured, time and status. Use patch-based training and small CPU fixtures; pin versions. Run unit tests for physical units, interpolation, metrics, synthetic forward operator and label handling; integration test phantom -> inference -> measurement -> report.

## Research controls
No cherry-picked slices: select cases by published selection rule, include failure examples; preserve test split and log all exclusions. If metadata or access is unavailable, use synthetic data and label the experiment simulation only. External clinical validation requires suitable expertise and separate protocol; imaging metrics are not evidence of clinical efficacy.

## Sources / required reading
- Medical Segmentation Decathlon official download list: https://medicaldecathlon.com/dataaws/
- TCIA QIN-PET-PHANTOM: https://www.cancerimagingarchive.net/collection/qin-pet-phantom/ (DOI 10.7937/k9/tcia.2015.zpukhckb)
- fastMRI resource and access: https://fastmri.med.nyu.edu/ ; https://datacatalog.med.nyu.edu/dataset/10389
- Metrics Reloaded (2024): https://www.nature.com/articles/s41592-023-02151-z
- CLAIM reporting checklist: https://github.com/RSNA/claim
Verify DICOM standard definitions, official image-processing library docs, U-Net/nnU-Net references, PET measurement standards and applicable reconstruction references before implementation. Record equations with source and reproduce reference fixtures. Do not represent any protocol as a clinically validated method.
