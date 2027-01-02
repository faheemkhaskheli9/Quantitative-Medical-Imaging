"""QMI-021: Quantitative radiomics repeatability and discretization/mask sensitivity.

Evaluates first-order and 3-D GLCM texture features on deterministic digital phantoms
under repeat-scan noise, discretization changes (fixed bin width vs. fixed bin count),
and 1-voxel ROI mask erosion. Repeatability metrics (ICC(2,1), within-phantom CV,
Spearman rank correlation vs. reference) are grouped strictly by base phantom object
so technical repeats never inflate biological sample size.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.stats import skew, spearmanr

from .geometry import Volume, binary_array
from .phantoms import phantom
from .reporting import array_hash, write_run

FEATURE_NAMES = (
    "mean",
    "std",
    "iqr",
    "p90",
    "skewness",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_entropy",
)


def discretize_roi(values: np.ndarray, *, mode: str = "fixed_bin_width", bin_width: float = 0.15, n_bins: int = 16) -> tuple[np.ndarray, int]:
    """Discretize ROI intensities using either fixed bin width or fixed bin count."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("discretize_roi requires finite non-empty values")
    if mode == "fixed_bin_width":
        if bin_width <= 0:
            raise ValueError("bin_width must be positive")
        lo = float(np.min(arr))
        q = np.floor((arr - lo) / bin_width).astype(int)
        q = np.clip(q, 0, 63)
        return q, int(max(q.max() + 1, 2))
    if mode == "fixed_bin_count":
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi - lo < 1e-12:
            return np.zeros(arr.shape, dtype=int), n_bins
        scaled = (arr - lo) / (hi - lo)
        q = np.floor(scaled * n_bins).astype(int)
        q = np.clip(q, 0, n_bins - 1)
        return q, n_bins
    raise ValueError(f"unknown discretization mode: {mode}")


def _glcm_3d_features(image: np.ndarray, mask: np.ndarray, *, mode: str, bin_width: float, n_bins: int) -> dict[str, float]:
    roi_vals = image[mask]
    q_roi, levels = discretize_roi(roi_vals, mode=mode, bin_width=bin_width, n_bins=n_bins)
    q_vol = np.full(image.shape, -1, dtype=int)
    q_vol[mask] = q_roi

    cooc = np.zeros((levels, levels), dtype=float)
    # 3 orthogonal 1-voxel offsets (symmetric)
    for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a = q_vol[: image.shape[0] - dx, : image.shape[1] - dy, : image.shape[2] - dz]
        b = q_vol[dx:, dy:, dz:]
        valid = (a >= 0) & (b >= 0)
        if np.any(valid):
            va = a[valid]
            vb = b[valid]
            np.add.at(cooc, (va, vb), 1.0)
            np.add.at(cooc, (vb, va), 1.0)

    total = float(cooc.sum())
    if total <= 0.0:
        return {"glcm_contrast": 0.0, "glcm_homogeneity": 1.0, "glcm_entropy": 0.0}
    p = cooc / total
    ii, jj = np.indices((levels, levels))
    diff = ii - jj
    contrast = float(np.sum((diff ** 2) * p))
    homogeneity = float(np.sum(p / (1.0 + np.abs(diff))))
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_entropy": entropy,
    }


def extract_radiomics(
    image: Volume,
    mask: Volume,
    *,
    discretization: str = "fixed_bin_width",
    bin_width: float = 0.15,
    n_bins: int = 16,
    erode_voxels: int = 0,
) -> dict[str, float | int | str]:
    """Extract first-order and 3-D GLCM radiomic features from an aligned physical-space ROI."""
    if not image.aligned(mask):
        raise ValueError("image and mask geometry mismatch")
    m = binary_array(mask.data)
    if erode_voxels > 0:
        m = binary_erosion(m, iterations=int(erode_voxels))
    n_vox = int(np.sum(m))
    if n_vox < 8:
        return {
            "status": "too_small_roi",
            "roi_voxels": n_vox,
            **{k: None for k in FEATURE_NAMES},
        }
    vals = np.asarray(image.data, dtype=float)[m]
    q25, q75, q90 = np.percentile(vals, [25.0, 75.0, 90.0])
    s_val = float(skew(vals)) if np.std(vals) > 1e-12 else 0.0
    glcm = _glcm_3d_features(
        np.asarray(image.data, dtype=float), m, mode=discretization, bin_width=bin_width, n_bins=n_bins
    )
    return {
        "status": "valid",
        "roi_voxels": n_vox,
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "iqr": float(q75 - q25),
        "p90": float(q90),
        "skewness": s_val,
        **glcm,
    }


def icc_2_1(matrix: np.ndarray) -> float | None:
    """Two-way random-effects absolute-agreement single-measure ICC(2,1).

    ``matrix`` has shape ``(n_objects, k_repeats)``.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        return None
    n, k = x.shape
    grand = float(np.mean(x))
    row_means = np.mean(x, axis=1, keepdims=True)
    col_means = np.mean(x, axis=0, keepdims=True)
    ss_rows = float(k * np.sum((row_means - grand) ** 2))
    ss_cols = float(n * np.sum((col_means - grand) ** 2))
    ss_err = float(np.sum((x - row_means - col_means + grand) ** 2))
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    if abs(denom) < 1e-12:
        return None
    return float((ms_r - ms_e) / denom)


def run_radiomics(output, *, seed: int = 17, n_phantoms: int = 8, n_repeats: int = 3) -> list[dict]:
    """Run QMI-021 radiomics repeatability and discretization/mask sensitivity study."""
    if n_phantoms < 3 or n_repeats < 2:
        raise ValueError("need at least 3 phantoms and 2 repeats")
    t0 = perf_counter()

    # Deterministic heterogeneous digital phantom objects (varying shape, radius, and contrast)
    base_specs = []
    for i in range(n_phantoms):
        kind = ["sphere", "ellipsoid", "cuboid"][i % 3]
        scale = 4.8 + 0.35 * i
        radius = [scale, scale, scale] if kind == "sphere" else [scale, scale * 1.1, scale * 0.85]
        spacing = (1.0, 1.0, 1.0) if i % 2 == 0 else (1.0, 1.0, 1.5)
        contrast_gain = 0.8 + 0.12 * i
        base_specs.append((f"phantom-{i:02d}", kind, radius, spacing, contrast_gain))

    conditions = (
        ("reference_fbw", "fixed_bin_width", 0.15, 16, 0),
        ("discretize_fbc16", "fixed_bin_count", 0.15, 16, 0),
        ("discretize_fbw_coarse", "fixed_bin_width", 0.30, 16, 0),
        ("mask_eroded_1vox", "fixed_bin_width", 0.15, 16, 1),
    )

    hashes = {}
    cases = []
    # Store per-(condition, feature) matrix of shape (n_phantoms, n_repeats)
    matrices: dict[tuple[str, str], np.ndarray] = {
        (cname, feat): np.full((n_phantoms, n_repeats), np.nan, dtype=float)
        for cname, *_ in conditions
        for feat in FEATURE_NAMES
    }

    for p_idx, (pid, kind, radius, spacing, gain) in enumerate(base_specs):
        for r_idx in range(n_repeats):
            img, mask, _ = phantom(
                kind, (24, 24, 24), spacing, "identity", radius, 0.22, seed + p_idx * 31 + r_idx
            )
            scaled_img = Volume(img.data * gain, img.affine)
            if r_idx == 0:
                hashes[f"{pid}-rep0-image"] = array_hash(scaled_img.data)
                hashes[f"{pid}-rep0-mask"] = array_hash(mask.data)
            for cname, disc_mode, bw, nb, erode in conditions:
                feats = extract_radiomics(
                    scaled_img, mask, discretization=disc_mode, bin_width=bw, n_bins=nb, erode_voxels=erode
                )
                cases.append({
                    "case": pid,
                    "repeat": r_idx,
                    "condition": cname,
                    "discretization": disc_mode,
                    "erode_voxels": erode,
                    **feats,
                })
                if feats["status"] == "valid":
                    for feat in FEATURE_NAMES:
                        matrices[(cname, feat)][p_idx, r_idx] = float(feats[feat])

    rows = []
    for cname, disc_mode, bw, nb, erode in conditions:
        for feat in FEATURE_NAMES:
            mat = matrices[(cname, feat)]
            ref_mat = matrices[("reference_fbw", feat)]
            valid_rows = np.all(np.isfinite(mat), axis=1)
            sub = mat[valid_rows]
            icc = icc_2_1(sub) if len(sub) >= 2 else None
            # Within-phantom CV averaged across base phantoms
            row_means = np.mean(sub, axis=1)
            row_sds = np.std(sub, axis=1, ddof=1)
            denom = np.maximum(np.abs(row_means), 1e-6)
            within_cv = float(np.mean(row_sds / denom)) if len(sub) else None
            # Spearman rank stability vs. reference condition (averaged across repeats per phantom)
            ref_valid = valid_rows & np.all(np.isfinite(ref_mat), axis=1)
            rho = None
            mean_rel_shift = None
            if np.sum(ref_valid) >= 3:
                cur_obj = np.mean(mat[ref_valid], axis=1)
                ref_obj = np.mean(ref_mat[ref_valid], axis=1)
                if np.std(cur_obj) > 1e-12 and np.std(ref_obj) > 1e-12:
                    val = spearmanr(ref_obj, cur_obj).statistic
                    rho = float(val) if np.isfinite(val) else None
                mean_rel_shift = float(np.mean(np.abs(cur_obj - ref_obj) / np.maximum(np.abs(ref_obj), 1e-6)))
            rows.append({
                "condition": cname,
                "feature": feat,
                "discretization": disc_mode,
                "erode_voxels": erode,
                "n_phantoms": int(np.sum(valid_rows)),
                "n_repeats": n_repeats,
                "icc_2_1": icc,
                "within_phantom_cv": within_cv,
                "spearman_vs_reference": rho,
                "mean_rel_shift_vs_reference": mean_rel_shift,
            })

    config = {
        "experiment": "qmi021_radiomics_repeatability",
        "seed": seed,
        "n_phantoms": n_phantoms,
        "n_repeats": n_repeats,
        "features": list(FEATURE_NAMES),
        "conditions": [c[0] for c in conditions],
    }
    limitations = [
        "Digital synthetic phantoms only; cannot substitute for physical scanner or clinical patient repeatability.",
        "Technical repeats are grouped strictly by base phantom object (ICC(2,1) and within-phantom CV).",
        "3-D GLCM uses 3 orthogonal 1-voxel offsets; isotropic resampling and IBSI full compliance are not claimed.",
        "No clinical prognostic or diagnostic validation.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
