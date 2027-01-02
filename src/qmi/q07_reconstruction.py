"""Q07: Learned vs. data-consistent MRI reconstruction and lesion-erasure/hallucination audit.

Compares four reconstruction methods on fixed Cartesian undersampling masks (R=2, 4):
  - ``zero_filled``: zero-filled inverse FFT baseline
  - ``tv_dc``: iterative TV with hard k-space data consistency
  - ``learned_no_dc``: train-fitted 5x5 patch Ridge residual denoiser without k-space DC
  - ``learned_dc_unrolled``: same train-fitted denoiser unrolled with hard k-space DC

Evaluates global NMSE/SSIM, sampled k-space DC residual, lesion-present ROI bias
(detecting lesion erasure/underestimation), and matched lesion-absent ROI peak error
(detecting hallucinated structures). Synthetic k-space only; arbitrary intensity units.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

from .reconstruction import (
    acquire_kspace,
    cartesian_mask,
    fft2c,
    ifft2c,
    mri_phantom,
    reconstruction_metrics,
    tv_reconstruct,
    zero_filled_reconstruct,
)
from .reporting import array_hash, write_run


def _extract_patches(img: np.ndarray, patch: int = 5) -> np.ndarray:
    pad = patch // 2
    padded = np.pad(np.asarray(img, dtype=float), pad, mode="reflect")
    windows = sliding_window_view(padded, (patch, patch))
    return windows.reshape(-1, patch * patch)


@dataclass
class PatchRidgeReconstructor:
    model: Ridge
    patch: int = 5

    @classmethod
    def fit(cls, train_pairs: list[tuple[np.ndarray, np.ndarray]], *, patch: int = 5, alpha: float = 1.0) -> "PatchRidgeReconstructor":
        xs, ys = [], []
        for zf_mag, gt_mag in train_pairs:
            xs.append(_extract_patches(zf_mag, patch))
            ys.append(np.asarray(gt_mag, dtype=float).ravel())
        reg = Ridge(alpha=alpha).fit(np.vstack(xs), np.concatenate(ys))
        return cls(model=reg, patch=patch)

    def denoise_magnitude(self, mag: np.ndarray) -> np.ndarray:
        pred = self.model.predict(_extract_patches(mag, self.patch)).reshape(mag.shape)
        return np.clip(pred, 0.0, 2.0)

    def reconstruct_no_dc(self, kspace_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        zf = zero_filled_reconstruct(kspace_obs, mask)
        mag = self.denoise_magnitude(np.abs(zf))
        return mag.astype(np.complex128)

    def reconstruct_dc_unrolled(self, kspace_obs: np.ndarray, mask: np.ndarray, *, steps: int = 3) -> np.ndarray:
        x = zero_filled_reconstruct(kspace_obs, mask)
        for _ in range(max(1, int(steps))):
            phase = np.exp(1j * np.angle(x))
            denoised = self.denoise_magnitude(np.abs(x)) * phase
            k_est = fft2c(denoised)
            k_dc = np.where(mask, kspace_obs, k_est)
            x = ifft2c(k_dc)
        return x


def run_q07(
    output,
    *,
    seed: int = 31,
    shape: tuple[int, int] = (64, 64),
    accelerations: tuple[int, ...] = (2, 4),
    noise_sigma: float = 0.01,
    n_train: int = 6,
    n_test: int = 4,
) -> list[dict]:
    """Run Q07 learned vs. data-consistent MRI reconstruction benchmark."""
    t0 = perf_counter()
    # Fit separate denoiser per acceleration strictly on training phantoms (never test!)
    train_phantoms = [mri_phantom(size=shape[0], seed=seed + i) for i in range(n_train)]
    test_phantoms = [mri_phantom(size=shape[0], seed=seed + 100 + i) for i in range(n_test)]

    hashes = {f"test-{i:02d}": array_hash(p.image) for i, p in enumerate(test_phantoms)}
    cases = []
    rows = []

    for acc in accelerations:
        mask = cartesian_mask(shape, acceleration=acc, seed=seed + acc)
        hashes[f"mask-R{acc}"] = array_hash(mask.astype(np.uint8))

        # Train learned patch denoiser strictly on training phantoms under this mask
        train_pairs = []
        for idx, tp in enumerate(train_phantoms):
            k_tr = acquire_kspace(tp.image, mask, noise_sigma=noise_sigma, seed=seed + 10 * acc + idx)
            zf_tr = np.abs(zero_filled_reconstruct(k_tr, mask))
            train_pairs.append((zf_tr, np.abs(tp.image)))
        denoiser = PatchRidgeReconstructor.fit(train_pairs, patch=5, alpha=1.0)

        methods = (
            ("zero_filled", lambda k, m: zero_filled_reconstruct(k, m)),
            ("tv_dc", lambda k, m: tv_reconstruct(k, m, lam=0.02, steps=20, enforce_dc=True)),
            ("learned_no_dc", lambda k, m: denoiser.reconstruct_no_dc(k, m)),
            ("learned_dc_unrolled", lambda k, m: denoiser.reconstruct_dc_unrolled(k, m, steps=3)),
        )

        for mname, recon_fn in methods:
            cond_cases = []
            hallucination_peaks = []
            for idx, tp in enumerate(test_phantoms):
                # 1. Lesion-present reconstruction
                k_obs = acquire_kspace(tp.image, mask, noise_sigma=noise_sigma, seed=seed + 500 + acc * 20 + idx)
                recon = recon_fn(k_obs, mask)
                met = reconstruction_metrics(tp, recon, k_obs, mask)

                # 2. Matched lesion-absent control (replace lesion with local background intensity)
                absent_img = tp.image.copy()
                bg_mean = float(np.mean(tp.image[tp.background_mask]))
                absent_img[tp.lesion_mask] = bg_mean
                k_abs = acquire_kspace(absent_img, mask, noise_sigma=noise_sigma, seed=seed + 900 + acc * 20 + idx)
                recon_abs = recon_fn(k_abs, mask)
                absent_roi_peak_err = float(np.max(np.abs(np.abs(recon_abs)[tp.lesion_mask] - bg_mean)))
                hallucination_peaks.append(absent_roi_peak_err)

                rec = {
                    "condition": f"R{acc}_sigma{noise_sigma:.2f}",
                    "acceleration": acc,
                    "method": mname,
                    "case": f"test-{idx:02d}",
                    **met,
                    "absent_roi_peak_error": absent_roi_peak_err,
                }
                cond_cases.append(rec)
                cases.append(rec)

            rows.append({
                "condition": f"R{acc}_sigma{noise_sigma:.2f}",
                "acceleration": acc,
                "method": mname,
                "n_cases": len(cond_cases),
                "mean_nmse": float(np.mean([r["nmse"] for r in cond_cases])),
                "mean_ssim": float(np.mean([r["ssim"] for r in cond_cases])),
                "mean_dc_residual": float(np.mean([r["kspace_dc_rel_error"] for r in cond_cases])),
                "mean_lesion_rel_error": float(np.mean([r["lesion_abs_rel_error"] for r in cond_cases])),
                "mean_roi_dice": float(np.mean([r["lesion_roi_dice"] for r in cond_cases if r["lesion_roi_dice"] is not None])),
                "mean_absent_roi_peak_error": float(np.mean(hallucination_peaks)),
            })

    config = {
        "experiment": "q07_learned_vs_dc_mri_reconstruction",
        "seed": seed,
        "shape": list(shape),
        "accelerations": list(accelerations),
        "noise_sigma": noise_sigma,
        "n_train": n_train,
        "n_test": n_test,
        "methods": ["zero_filled", "tv_dc", "learned_no_dc", "learned_dc_unrolled"],
    }
    limitations = [
        "Single-coil synthetic Cartesian k-space only; multi-coil fastMRI raw k-space not accessed.",
        "Learned baseline is a compact 5x5 patch Ridge denoiser trained on synthetic phantoms, not a deep unrolled network.",
        "Reconstructed magnitudes are arbitrary intensity units, never quantitative physical concentrations.",
        "No clinical diagnostic validation.",
    ]
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
