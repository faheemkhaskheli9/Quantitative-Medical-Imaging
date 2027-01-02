"""Q05: synthetic PET sphere phantom partial-volume and recovery benchmark (QMI-015).

Models NEMA-IEC-inspired hot spheres (10 to 37 mm diameter) in a warm background under
paired 3-D Gaussian PSF reconstructions differing in effective spatial resolution (FWHM)
and noise. Recovery coefficients are computed only when reference activity is supplied.
No patient-specific dosimetry or clinical SUV claims.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from .geometry import Volume, binary_array
from .reporting import array_hash, write_run

NEMA_DIAMETERS_MM = (10.0, 13.0, 17.0, 22.0, 28.0, 37.0)
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass(frozen=True)
class PETSpherePhantom:
    activity: Volume
    sphere_mask: Volume
    background_mask: Volume
    diameter_mm: float
    hot_kbq_ml: float
    bg_kbq_ml: float


def pet_sphere_phantom(
    diameter_mm: float,
    *,
    spacing_mm: tuple[float, float, float] = (2.0, 2.0, 2.0),
    grid_shape: tuple[int, int, int] = (32, 32, 32),
    hot_kbq_ml: float = 20.0,
    bg_kbq_ml: float = 5.0,
) -> PETSpherePhantom:
    """Create a 3-D physical-coordinate hot sphere phantom with surrounding background annulus."""
    if diameter_mm <= 0 or hot_kbq_ml <= bg_kbq_ml or bg_kbq_ml <= 0:
        raise ValueError("require positive diameter and hot_kbq_ml > bg_kbq_ml > 0")
    affine = np.diag([spacing_mm[0], spacing_mm[1], spacing_mm[2], 1.0])
    coords = np.indices(grid_shape, dtype=float)
    center = (np.asarray(grid_shape, dtype=float) - 1.0) / 2.0
    dist_mm = np.sqrt(
        sum(((coords[ax] - center[ax]) * spacing_mm[ax]) ** 2 for ax in range(3))
    )
    radius_mm = diameter_mm / 2.0
    sphere = dist_mm <= radius_mm
    # Background annulus separated from the sphere boundary by at least 6 mm to avoid spill-out
    bg_annulus = (dist_mm >= radius_mm + 6.0) & (dist_mm <= radius_mm + 12.0)
    if not sphere.any() or not bg_annulus.any():
        raise ValueError("grid too small for requested sphere diameter and background annulus")
    data = np.full(grid_shape, bg_kbq_ml, dtype=float)
    data[sphere] = hot_kbq_ml
    return PETSpherePhantom(
        activity=Volume(data, affine),
        sphere_mask=Volume(sphere, affine),
        background_mask=Volume(bg_annulus, affine),
        diameter_mm=float(diameter_mm),
        hot_kbq_ml=float(hot_kbq_ml),
        bg_kbq_ml=float(bg_kbq_ml),
    )


def simulate_pet_reconstruction(
    true_activity: Volume,
    *,
    psf_fwhm_mm: float,
    rel_noise: float,
    seed: int = 17,
) -> Volume:
    """Apply physical-space 3-D Gaussian PSF blur and relative activity noise."""
    if psf_fwhm_mm < 0 or rel_noise < 0:
        raise ValueError("psf_fwhm_mm and rel_noise must be >= 0")
    sigma_vox = (psf_fwhm_mm * FWHM_TO_SIGMA) / true_activity.spacing_mm
    blurred = gaussian_filter(true_activity.data.astype(float), sigma=sigma_vox, mode="nearest")
    if rel_noise > 0:
        rng = np.random.default_rng(seed)
        noisy = blurred + rng.normal(0.0, rel_noise * np.maximum(blurred, 1e-6))
    else:
        noisy = blurred
    return Volume(np.maximum(noisy, 0.0), true_activity.affine)


def measure_pet_sphere(
    measured: Volume,
    sphere_mask: Volume,
    background_mask: Volume,
    *,
    hot_true_kbq_ml: float | None = None,
    bg_true_kbq_ml: float | None = None,
) -> dict:
    """Measure native activity, background variability, and (only with reference) recovery coefficients."""
    if not measured.aligned(sphere_mask) or not measured.aligned(background_mask):
        raise ValueError("PET volume and ROI masks are not aligned in physical space")
    s_mask = binary_array(sphere_mask.data)
    b_mask = binary_array(background_mask.data)
    if not s_mask.any() or not b_mask.any():
        raise ValueError("empty PET ROI mask")
    s_vals = measured.data[s_mask].astype(float)
    b_vals = measured.data[b_mask].astype(float)
    mean_s = float(s_vals.mean())
    max_s = float(s_vals.max())
    mean_b = float(b_vals.mean())
    std_b = float(b_vals.std(ddof=1)) if len(b_vals) > 1 else 0.0
    bg_var_pct = (100.0 * std_b / mean_b) if mean_b > 0 else None

    has_ref = (
        hot_true_kbq_ml is not None
        and bg_true_kbq_ml is not None
        and hot_true_kbq_ml > bg_true_kbq_ml > 0
    )
    if has_ref:
        denom = hot_true_kbq_ml - bg_true_kbq_ml
        rc_mean = (mean_s - bg_true_kbq_ml) / denom
        rc_max = (max_s - bg_true_kbq_ml) / denom
        true_contrast = (hot_true_kbq_ml / bg_true_kbq_ml) - 1.0
        meas_contrast = (mean_s / mean_b) - 1.0 if mean_b > 0 else None
        cr_pct = (100.0 * meas_contrast / true_contrast) if meas_contrast is not None else None
        pve_bias = mean_s - hot_true_kbq_ml
    else:
        rc_mean = rc_max = cr_pct = pve_bias = None

    return {
        "sphere_voxels": int(s_mask.sum()),
        "mean_activity_kbq_ml": mean_s,
        "max_activity_kbq_ml": max_s,
        "bg_mean_kbq_ml": mean_b,
        "bg_variability_pct": bg_var_pct,
        "rc_mean": float(rc_mean) if rc_mean is not None else None,
        "rc_max": float(rc_max) if rc_max is not None else None,
        "contrast_recovery_pct": float(cr_pct) if cr_pct is not None else None,
        "pve_bias_kbq_ml": float(pve_bias) if pve_bias is not None else None,
    }


def run_q05(
    output,
    *,
    seed: int = 17,
    diameters_mm: tuple[float, ...] = NEMA_DIAMETERS_MM,
    n_repeats: int = 3,
):
    """Run Q05 synthetic PET partial-volume recovery study across sphere sizes & paired reconstructions."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    t0 = perf_counter()
    recons = (
        ("recon_sharp_4.5mm", 4.5, 0.08),
        ("recon_smooth_7.5mm", 7.5, 0.03),
    )
    hashes = {}
    rows, cases = [], []

    for d_idx, diam in enumerate(diameters_mm):
        ph = pet_sphere_phantom(diam)
        hashes[f"sphere-{diam:g}mm"] = array_hash(ph.activity.data)
        by_recon = {}
        for r_name, fwhm, noise in recons:
            rep_rows = []
            for rep in range(n_repeats):
                sim = simulate_pet_reconstruction(
                    ph.activity, psf_fwhm_mm=fwhm, rel_noise=noise, seed=seed + d_idx * 100 + rep
                )
                m = measure_pet_sphere(
                    sim,
                    ph.sphere_mask,
                    ph.background_mask,
                    hot_true_kbq_ml=ph.hot_kbq_ml,
                    bg_true_kbq_ml=ph.bg_kbq_ml,
                )
                entry = {
                    "diameter_mm": diam,
                    "reconstruction": r_name,
                    "psf_fwhm_mm": fwhm,
                    "rel_noise": noise,
                    "repeat": rep,
                    **m,
                }
                cases.append(entry)
                rep_rows.append(entry)
            by_recon[r_name] = rep_rows
            rows.append({
                "diameter_mm": diam,
                "reconstruction": r_name,
                "psf_fwhm_mm": fwhm,
                "rel_noise": noise,
                "n_repeats": n_repeats,
                "mean_rc_mean": float(np.mean([r["rc_mean"] for r in rep_rows])),
                "sd_rc_mean": float(np.std([r["rc_mean"] for r in rep_rows], ddof=1)) if n_repeats > 1 else 0.0,
                "mean_rc_max": float(np.mean([r["rc_max"] for r in rep_rows])),
                "mean_contrast_recovery_pct": float(np.mean([r["contrast_recovery_pct"] for r in rep_rows])),
                "mean_bg_variability_pct": float(np.mean([r["bg_variability_pct"] for r in rep_rows])),
                "mean_pve_bias_kbq_ml": float(np.mean([r["pve_bias_kbq_ml"] for r in rep_rows])),
            })

    config = {
        "experiment": "q05_pet_partial_volume_recovery",
        "seed": seed,
        "diameters_mm": list(diameters_mm),
        "n_repeats": n_repeats,
        "reconstructions": [
            {"name": n, "psf_fwhm_mm": f, "rel_noise": rn} for n, f, rn in recons
        ],
        "units": "kBq/mL (synthetic)",
    }
    limitations = [
        "Synthetic 3-D Gaussian PSF phantom only; not physical TCIA QIN-PET-PHANTOM scanner acquisitions.",
        "Recovery coefficients are reported only because analytic reference activity is known.",
        "No clinical SUV normalization, radiopharmaceutical timing, or patient dosimetry.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
