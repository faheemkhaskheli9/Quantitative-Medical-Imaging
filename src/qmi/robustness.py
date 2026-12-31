"""Q03: physical-spacing and noise perturbation sensitivity study (QMI-012).

Evaluates 2-D and 3-D context baselines under controlled physical resampling and
additive intensity noise, always restoring predictions to native physical coordinates
before measuring Dice, HD95, and paired volume-error deltas against clean predictions.
"""
from time import perf_counter

import numpy as np

from .datasets import file_sha256, load_pair, read_manifest
from .geometry import Volume
from .preprocessing import resample
from .quantification import compare_masks
from .reporting import array_hash, write_run
from .segment_experiment import synthetic_pairs
from .segmentation import fit_context, predict_context


def resample_to_spacing(source: Volume, target_spacing_mm, *, is_mask: bool = False) -> Volume:
    """Resample volume to new physical spacing covering the same physical extent."""
    target_spacing = np.asarray(target_spacing_mm, dtype=float)
    if target_spacing.shape != (3,) or not np.isfinite(target_spacing).all() or np.any(target_spacing <= 0):
        raise ValueError("target_spacing_mm must be 3 positive finite numbers")
    src_spacing = source.spacing_mm
    scale = src_spacing / target_spacing
    target_shape = tuple(max(3, int(round(n * s))) for n, s in zip(source.data.shape, scale))
    target_affine = source.affine.copy()
    for axis in range(3):
        col = source.affine[:3, axis]
        unit = col / np.linalg.norm(col)
        target_affine[:3, axis] = unit * target_spacing[axis]
    return resample(source, target_shape, target_affine, is_mask=is_mask)


def add_noise(source: Volume, sigma: float, seed: int) -> Volume:
    """Add deterministic zero-mean Gaussian intensity noise preserving physical geometry."""
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("noise sigma must be finite and >= 0")
    if sigma == 0:
        return Volume(source.data.copy(), source.affine)
    rng = np.random.default_rng(seed)
    noisy = source.data.astype(float) + rng.normal(0.0, sigma, size=source.data.shape)
    return Volume(noisy, source.affine)


def run_q03(
    output,
    manifest_path=None,
    *,
    seed: int = 17,
    data_seed: int | None = None,
    spacings: tuple[tuple[float, float, float], ...] = ((1.0, 1.0, 2.0), (1.5, 1.5, 3.0)),
    noise_sigmas: tuple[float, ...] = (0.15, 0.35),
):
    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if manifest_path:
        manifest, entries = read_manifest(manifest_path)
        source = manifest["source"]

        def pairs(role=None):
            for i, entry in enumerate(entries):
                if role is None or entry[1] == role:
                    yield i, load_pair(entry)
    else:
        toy = synthetic_pairs(data_seed)
        source = "synthetic_phantoms"

        def pairs(role=None):
            for i, entry in enumerate(toy):
                if role is None or entry[1] == role:
                    yield i, entry

    hashes = {}
    for i, (_, role, im, mask) in pairs():
        key = f"{role}-{i:04}"
        hashes[key + "-image"] = array_hash(im.data)
        hashes[key + "-mask"] = array_hash(mask.data)
        hashes[key + "-affine"] = array_hash(im.affine)

    perturbations: list[tuple[str, str, object]] = [("clean", "native", None)]
    for sp in spacings:
        label = "x".join(f"{v:g}" for v in sp) + "mm"
        perturbations.append(("spacing", label, tuple(float(v) for v in sp)))
    for sig in noise_sigmas:
        perturbations.append(("noise", f"sigma={sig:g}", float(sig)))

    rows, cases = [], []
    test_items = list(pairs("test"))
    for mode in ("2d", "3d"):
        train = ((im, mask) for _, (_, _, im, mask) in pairs("train"))
        model = fit_context(train, mode, seed)
        clean_by_case = {}
        for pkind, plevel, param in perturbations:
            selected = []
            for i, (_, _, image, mask) in test_items:
                cid = f"test-{i:04}"
                if pkind == "clean":
                    pred = predict_context(model, image, mode)
                elif pkind == "spacing":
                    resampled_im = resample_to_spacing(image, param, is_mask=False)
                    pred_resampled = predict_context(model, resampled_im, mode)
                    pred = resample(pred_resampled, image.data.shape, image.affine, is_mask=True)
                else:
                    noisy_im = add_noise(image, param, data_seed * 100 + i)
                    pred = predict_context(model, noisy_im, mode)

                metrics = compare_masks(mask, pred)
                if pkind == "clean":
                    clean_by_case[cid] = metrics
                base = clean_by_case[cid]
                delta_abs_err = metrics["absolute_error_ml"] - base["absolute_error_ml"]
                delta_signed_err = metrics["signed_error_ml"] - base["signed_error_ml"]
                delta_dice = (
                    metrics["dice"] - base["dice"]
                    if metrics["dice"] is not None and base["dice"] is not None
                    else None
                )
                entry = {
                    "case": cid,
                    "mode": mode,
                    "perturbation": pkind,
                    "level": plevel,
                    **metrics,
                    "paired_delta_absolute_error_ml": float(delta_abs_err),
                    "paired_delta_signed_error_ml": float(delta_signed_err),
                    "paired_delta_dice": float(delta_dice) if delta_dice is not None else None,
                }
                cases.append(entry)
                selected.append(entry)

            dice_vals = [r["dice"] for r in selected if r["dice"] is not None]
            ddice_vals = [r["paired_delta_dice"] for r in selected if r["paired_delta_dice"] is not None]
            rows.append({
                "mode": mode,
                "perturbation": pkind,
                "level": plevel,
                "n_test": len(selected),
                "mean_dice": float(np.mean(dice_vals)) if dice_vals else None,
                "mean_absolute_error_ml": float(np.mean([r["absolute_error_ml"] for r in selected])),
                "mean_signed_error_ml": float(np.mean([r["signed_error_ml"] for r in selected])),
                "mean_paired_delta_absolute_error_ml": float(
                    np.mean([r["paired_delta_absolute_error_ml"] for r in selected])
                ),
                "mean_paired_delta_dice": float(np.mean(ddice_vals)) if ddice_vals else None,
                "empty_masks": sum(r["status"] != "valid" for r in selected),
            })

    config = {
        "experiment": "q03_spacing_noise_sensitivity",
        "source": source,
        "seed": seed,
        "data_seed": data_seed,
        "spacings_mm": [list(s) for s in spacings],
        "noise_sigmas": list(noise_sigmas),
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
    }
    limitations = [
        "Classical 2-D/3-D context logistic baselines, not U-Nets.",
        "Spacing perturbations use trilinear image resampling and nearest-neighbor mask restoration to native coordinates.",
        "No clinical outcome or scanner-harmonization validation.",
    ]
    if not manifest_path:
        limitations.append("Synthetic phantoms only; CT dataset not accessed.")
    write_run(
        output, config, rows, cases, hashes, perf_counter() - start, limitations,
        synthetic=not bool(manifest_path),
    )
    return rows
