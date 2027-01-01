"""QMI-016/017: synthetic Cartesian MRI k-space operators and Q06 reconstruction baselines.

All intensities are arbitrary synthetic MRI magnitude units, not quantitative physical
concentrations. Evaluates global fidelity (NMSE, PSNR, SSIM), k-space data consistency,
and downstream focal-lesion ROI bias separately to test whether image-fidelity metrics
alone characterize downstream quantitative measurements (H5).
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from .reporting import array_hash, write_run


@dataclass(frozen=True)
class MRIPhantom:
    image: np.ndarray
    lesion_mask: np.ndarray
    background_mask: np.ndarray
    lesion_radius_px: float
    lesion_contrast: float


def fft2c(image: np.ndarray) -> np.ndarray:
    """Centered unitary 2-D Fourier transform (Parseval-preserving)."""
    x = np.asarray(image, dtype=np.complex128)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite 2-D image")
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x), norm="ortho"))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Exact inverse of ``fft2c``."""
    k = np.asarray(kspace, dtype=np.complex128)
    if k.ndim != 2 or not np.isfinite(k).all():
        raise ValueError("expected finite 2-D k-space")
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k), norm="ortho"))


def cartesian_mask(shape: tuple[int, int], acceleration: int, *, center_fraction: float = 0.125, seed: int = 17) -> np.ndarray:
    """1-D phase-encoding Cartesian undersampling mask with fully sampled low-frequency center."""
    h, w = shape
    if h < 8 or w < 8 or acceleration < 1 or not 0 < center_fraction <= 1:
        raise ValueError("invalid shape, acceleration, or center_fraction")
    if acceleration == 1:
        return np.ones((h, w), dtype=bool)
    n_center = max(2, int(round(h * center_fraction)))
    start = (h - n_center) // 2
    end = start + n_center
    mask_1d = np.zeros(h, dtype=bool)
    mask_1d[start:end] = True
    target_lines = max(n_center, int(round(h / acceleration)))
    extra_needed = max(0, target_lines - int(mask_1d.sum()))
    if extra_needed > 0:
        outer = np.flatnonzero(~mask_1d)
        rng = np.random.default_rng(seed)
        chosen = rng.choice(outer, size=min(extra_needed, len(outer)), replace=False)
        mask_1d[chosen] = True
    return np.broadcast_to(mask_1d[:, None], (h, w)).copy()


def mri_phantom(
    size: int = 64,
    *,
    lesion_radius_px: float = 4.0,
    lesion_contrast: float = 0.45,
    seed: int = 17,
) -> MRIPhantom:
    """Deterministic 2-D synthetic phantom with organ background and small focal lesion."""
    if size < 16 or lesion_radius_px < 1.5:
        raise ValueError("invalid phantom size or lesion radius")
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size), dtype=float)
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    organ = ((yy - cy) / (size * 0.36)) ** 2 + ((xx - cx) / (size * 0.28)) ** 2 <= 1.0
    sub_organ = ((yy - (cy + size * 0.08)) / (size * 0.14)) ** 2 + ((xx - (cx - size * 0.08)) / (size * 0.12)) ** 2 <= 1.0
    ly = cy + float(rng.uniform(-size * 0.12, size * 0.05))
    lx = cx + float(rng.uniform(size * 0.02, size * 0.12))
    lesion = (yy - ly) ** 2 + (xx - lx) ** 2 <= lesion_radius_px ** 2

    img = np.zeros((size, size), dtype=float)
    img[organ] = 0.40
    img[sub_organ] = 0.25
    img[lesion] = 0.40 + lesion_contrast
    bg = organ & ~lesion & ~sub_organ
    return MRIPhantom(img, lesion, bg, float(lesion_radius_px), float(lesion_contrast))


def acquire_kspace(image: np.ndarray, mask: np.ndarray, *, noise_sigma: float = 0.0, seed: int = 17) -> np.ndarray:
    """Forward Cartesian k-space acquisition with optional complex Gaussian noise."""
    if noise_sigma < 0 or not np.isfinite(noise_sigma):
        raise ValueError("noise_sigma must be finite and >= 0")
    k_full = fft2c(image)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        noise = (rng.normal(0.0, noise_sigma, k_full.shape)
                 + 1j * rng.normal(0.0, noise_sigma, k_full.shape)) / np.sqrt(2.0)
        k_full = k_full + noise
    return np.where(mask, k_full, 0.0 + 0.0j)


def zero_filled_reconstruct(kspace: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-filled inverse FFT baseline returning complex image."""
    return ifft2c(np.where(mask, kspace, 0.0 + 0.0j))


def _tv_gradient(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Gradient of smooth isotropic total variation sum sqrt(|grad x|^2 + eps^2)."""
    dx = np.roll(x, -1, axis=1) - x
    dy = np.roll(x, -1, axis=0) - x
    dx[:, -1] = 0.0
    dy[-1, :] = 0.0
    norm = np.sqrt(np.abs(dx) ** 2 + np.abs(dy) ** 2 + eps * eps)
    px, py = dx / norm, dy / norm
    div_x = px - np.roll(px, 1, axis=1)
    div_x[:, 0] = px[:, 0]
    div_y = py - np.roll(py, 1, axis=0)
    div_y[0, :] = py[0, :]
    return -(div_x + div_y)


def tv_reconstruct(
    kspace: np.ndarray,
    mask: np.ndarray,
    *,
    lam: float = 0.015,
    steps: int = 40,
    step_size: float = 0.25,
    enforce_dc: bool = True,
) -> np.ndarray:
    """Iterative smooth-TV regularized reconstruction with optional exact k-space data consistency."""
    if lam < 0 or steps < 1 or step_size <= 0:
        raise ValueError("invalid TV reconstruction parameters")
    y = np.where(mask, kspace, 0.0 + 0.0j)
    x = ifft2c(y)
    for _ in range(steps):
        dc_grad = ifft2c(np.where(mask, fft2c(x) - y, 0.0 + 0.0j))
        x = x - step_size * (dc_grad + lam * _tv_gradient(x))
        if enforce_dc:
            x = ifft2c(np.where(mask, y, fft2c(x)))
    return x


def ssim_2d(reference: np.ndarray, estimate: np.ndarray, *, sigma: float = 1.5) -> float:
    """Standard Gaussian-windowed SSIM (Wang et al. 2004) in [−1, 1]."""
    x = np.asarray(reference, dtype=float)
    y = np.asarray(estimate, dtype=float)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("2-D arrays of equal shape required")
    data_range = float(x.max() - x.min())
    if data_range <= 0:
        raise ValueError("constant reference image has undefined SSIM")
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ux = gaussian_filter(x, sigma=sigma)
    uy = gaussian_filter(y, sigma=sigma)
    vx = np.maximum(gaussian_filter(x * x, sigma=sigma) - ux * ux, 0.0)
    vy = np.maximum(gaussian_filter(y * y, sigma=sigma) - uy * uy, 0.0)
    vxy = gaussian_filter(x * y, sigma=sigma) - ux * uy
    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return float(np.mean(num / den))


def reconstruction_metrics(phantom: MRIPhantom, recon_complex: np.ndarray, kspace_obs: np.ndarray, mask: np.ndarray) -> dict:
    """Compute image fidelity, k-space data consistency, and downstream focal-lesion ROI metrics."""
    ref = phantom.image
    est = np.abs(recon_complex)
    ref_energy = float(np.sum(ref * ref))
    mse = float(np.mean((est - ref) ** 2))
    nmse = float(np.sum((est - ref) ** 2) / ref_energy) if ref_energy > 0 else float("nan")
    peak = float(ref.max())
    psnr = float(10.0 * np.log10((peak * peak) / mse)) if mse > 0 else float("inf")
    ssim = ssim_2d(ref, est)

    y_obs = np.where(mask, kspace_obs, 0.0 + 0.0j)
    k_est = np.where(mask, fft2c(recon_complex), 0.0 + 0.0j)
    y_norm = float(np.linalg.norm(y_obs))
    dc_rel = float(np.linalg.norm(k_est - y_obs) / y_norm) if y_norm > 0 else 0.0

    true_lesion = float(ref[phantom.lesion_mask].mean())
    est_lesion = float(est[phantom.lesion_mask].mean())
    true_bg = float(ref[phantom.background_mask].mean())
    est_bg = float(est[phantom.background_mask].mean())
    true_cr = true_lesion / true_bg if true_bg > 0 else float("nan")
    est_cr = est_lesion / est_bg if est_bg > 0 else float("nan")

    # Simple midpoint threshold inside the organ to measure downstream ROI overlap
    thresh = 0.5 * (true_bg + true_lesion)
    pred_lesion = est >= thresh
    inter = int((pred_lesion & phantom.lesion_mask).sum())
    denom = int(pred_lesion.sum() + phantom.lesion_mask.sum())
    roi_dice = float(2 * inter / denom) if denom > 0 else None

    return {
        "nmse": nmse,
        "psnr_db": psnr if np.isfinite(psnr) else None,
        "ssim": ssim,
        "kspace_dc_rel_error": dc_rel,
        "lesion_mean_true": true_lesion,
        "lesion_mean_est": est_lesion,
        "lesion_mean_bias": est_lesion - true_lesion,
        "lesion_abs_rel_error": abs(est_lesion - true_lesion) / true_lesion,
        "contrast_ratio_error": est_cr - true_cr,
        "lesion_roi_dice": roi_dice,
    }


def run_q06(
    output,
    *,
    seed: int = 17,
    size: int = 64,
    accelerations: tuple[int, ...] = (1, 2, 4),
    noise_sigmas: tuple[float, ...] = (0.0, 0.02),
):
    """Run Q06 synthetic MRI reconstruction baseline comparison (zero-filled vs TV)."""
    t0 = perf_counter()
    phantom_specs = [
        (3.0, 0.40),
        (3.5, 0.50),
        (4.0, 0.45),
        (4.5, 0.35),
        (5.0, 0.45),
        (3.0, 0.55),
    ]
    phantoms = [
        (f"mri-{i:02d}", mri_phantom(size, lesion_radius_px=r, lesion_contrast=c, seed=seed + i))
        for i, (r, c) in enumerate(phantom_specs)
    ]
    hashes = {cid: array_hash(ph.image) for cid, ph in phantoms}

    methods = (
        ("zero_filled", lambda k, m: zero_filled_reconstruct(k, m)),
        ("tv_dc_moderate", lambda k, m: tv_reconstruct(k, m, lam=0.015, steps=35, enforce_dc=True)),
        ("tv_soft_strong", lambda k, m: tv_reconstruct(k, m, lam=0.08, steps=35, enforce_dc=False)),
    )

    rows, cases = [], []
    for acc in accelerations:
        mask = cartesian_mask((size, size), acc, seed=seed + acc * 10)
        hashes[f"mask-R{acc}"] = array_hash(mask)
        achieved_r = float(mask.size / mask.sum())
        for sigma in noise_sigmas:
            if acc == 1 and sigma > 0:
                continue  # keep R=1 as the exact noiseless round-trip control
            for method_name, recon_fn in methods:
                selected = []
                for idx, (cid, ph) in enumerate(phantoms):
                    k_obs = acquire_kspace(ph.image, mask, noise_sigma=sigma, seed=seed + 100 * acc + idx)
                    recon = recon_fn(k_obs, mask)
                    m = reconstruction_metrics(ph, recon, k_obs, mask)
                    entry = {
                        "case": cid,
                        "acceleration": acc,
                        "achieved_acceleration": achieved_r,
                        "noise_sigma": sigma,
                        "method": method_name,
                        "lesion_radius_px": ph.lesion_radius_px,
                        **m,
                    }
                    cases.append(entry)
                    selected.append(entry)
                dice_vals = [r["lesion_roi_dice"] for r in selected if r["lesion_roi_dice"] is not None]
                rows.append({
                    "acceleration": acc,
                    "achieved_acceleration": achieved_r,
                    "noise_sigma": sigma,
                    "method": method_name,
                    "n_cases": len(selected),
                    "mean_nmse": float(np.mean([r["nmse"] for r in selected])),
                    "mean_ssim": float(np.mean([r["ssim"] for r in selected])),
                    "max_kspace_dc_rel_error": float(np.max([r["kspace_dc_rel_error"] for r in selected])),
                    "mean_lesion_bias": float(np.mean([r["lesion_mean_bias"] for r in selected])),
                    "mean_lesion_abs_rel_error": float(np.mean([r["lesion_abs_rel_error"] for r in selected])),
                    "mean_contrast_ratio_error": float(np.mean([r["contrast_ratio_error"] for r in selected])),
                    "mean_lesion_roi_dice": float(np.mean(dice_vals)) if dice_vals else None,
                })

    config = {
        "experiment": "q06_mri_reconstruction_baselines",
        "seed": seed,
        "size": size,
        "accelerations": list(accelerations),
        "noise_sigmas": list(noise_sigmas),
        "n_phantoms": len(phantoms),
    }
    limitations = [
        "Synthetic 2-D single-coil Cartesian k-space phantoms only; not fastMRI or clinical multi-coil scans.",
        "Reconstructed magnitudes are arbitrary intensity units, never quantitative physical concentrations.",
        "Compares zero-filled FFT and smooth-TV baselines only; learned unrolled networks remain deferred (QMI-020).",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
