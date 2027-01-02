"""Q04: multi-seed ensemble volumetric uncertainty, voxel calibration, and conformal intervals (QMI-013).

Separately reports:
1. Voxel-level probability calibration (Brier score, 10-bin ECE, mean binary entropy),
2. Raw ensemble case-level volume intervals (ensemble range and 95% Student-t PI), and
3. Validation-calibrated split-conformal volumetric intervals (absolute, bias-corrected,
   and SD-normalized adaptive) fit strictly on the validation split.
"""
import math
from time import perf_counter

import numpy as np
from scipy import stats

from .datasets import file_sha256, load_pair, read_manifest
from .geometry import Volume, binary_array
from .phantoms import phantom
from .quantification import compare_masks, volume_ml
from .reporting import array_hash, write_run
from .segmentation import fit_context, predict_context_probs


def voxel_calibration(reference_mask: Volume, mean_prob: Volume, bins: int = 10) -> dict:
    """Voxel-level Brier score, 10-bin ECE, and mean binary entropy."""
    if not reference_mask.aligned(mean_prob):
        raise ValueError("reference mask and probability map are not aligned")
    y = binary_array(reference_mask.data).astype(float).ravel()
    p = np.clip(np.asarray(mean_prob.data, dtype=float).ravel(), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    q = np.clip(p, 1e-12, 1.0 - 1e-12)
    entropy = float(np.mean(-(q * np.log(q) + (1.0 - q) * np.log1p(-q))))
    return {"voxel_brier": brier, "voxel_ece": float(ece), "mean_voxel_entropy": entropy}


def volume_interval(member_volumes_ml: list[float], confidence: float = 0.95) -> dict:
    """Ensemble volume mean, sample SD, range, and Student-t prediction interval (clipped >= 0)."""
    vals = np.asarray(member_volumes_ml, dtype=float)
    k = len(vals)
    if k < 2 or not np.isfinite(vals).all():
        raise ValueError("at least two finite ensemble member volumes required")
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1))
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=k - 1))
    half = t_crit * sd * float(np.sqrt(1.0 + 1.0 / k))
    low = max(0.0, mean - half)
    high = mean + half
    r_low, r_high = float(vals.min()), float(vals.max())
    return {
        "member_volume_mean_ml": mean,
        "member_volume_sd_ml": sd,
        "range_low_ml": r_low,
        "range_high_ml": r_high,
        "range_width_ml": r_high - r_low,
        "pi95_low_ml": low,
        "pi95_high_ml": high,
        "pi95_width_ml": high - low,
    }


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n < 2 or not 0 < alpha < 1:
        raise ValueError("conformal calibration requires n >= 2 and 0 < alpha < 1")
    rank = min(n, math.ceil((n + 1) * (1.0 - alpha)))
    return float(s[rank - 1])


def fit_conformal_volume_calibrator(
    val_ref_ml,
    val_pred_ml,
    val_sd_ml,
    *,
    alpha: float = 0.10,
    eps: float = 1e-4,
) -> dict:
    """Fit split-conformal volumetric interval quantiles strictly on validation residuals."""
    ref = np.asarray(val_ref_ml, dtype=float)
    pred = np.asarray(val_pred_ml, dtype=float)
    sd = np.asarray(val_sd_ml, dtype=float)
    if not (ref.ndim == 1 and ref.shape == pred.shape == sd.shape and len(ref) >= 2):
        raise ValueError("validation arrays must be 1-D of equal length >= 2")
    signed_bias = float(np.mean(pred - ref))
    abs_scores = np.abs(pred - ref)
    bc_scores = np.abs((pred - signed_bias) - ref)
    norm_scores = bc_scores / (sd + eps)
    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "n_val": int(len(ref)),
        "eps": float(eps),
        "val_mean_signed_bias_ml": signed_bias,
        "q_abs_ml": _conformal_quantile(abs_scores, alpha),
        "q_bc_ml": _conformal_quantile(bc_scores, alpha),
        "q_adaptive_factor": _conformal_quantile(norm_scores, alpha),
    }


def apply_conformal_intervals(pred_ml: float, sd_ml: float, calibrator: dict) -> dict:
    """Apply validation-fitted split-conformal quantiles to a held-out test prediction."""
    q_abs = calibrator["q_abs_ml"]
    abs_lo, abs_hi = max(0.0, pred_ml - q_abs), pred_ml + q_abs

    center_bc = pred_ml - calibrator["val_mean_signed_bias_ml"]
    q_bc = calibrator["q_bc_ml"]
    bc_lo, bc_hi = max(0.0, center_bc - q_bc), center_bc + q_bc

    half_adapt = calibrator["q_adaptive_factor"] * (sd_ml + calibrator["eps"])
    ad_lo, ad_hi = max(0.0, center_bc - half_adapt), center_bc + half_adapt
    return {
        "conformal_abs_low_ml": abs_lo,
        "conformal_abs_high_ml": abs_hi,
        "conformal_abs_width_ml": abs_hi - abs_lo,
        "conformal_bc_low_ml": bc_lo,
        "conformal_bc_high_ml": bc_hi,
        "conformal_bc_width_ml": bc_hi - bc_lo,
        "conformal_adaptive_low_ml": ad_lo,
        "conformal_adaptive_high_ml": ad_hi,
        "conformal_adaptive_width_ml": ad_hi - ad_lo,
    }


def _synthetic_uncertainty_pairs(seed: int, n_train: int = 12, n_val: int = 19, n_test: int = 12):
    pairs = []
    total = n_train + n_val + n_test
    for i in range(total):
        role = "train" if i < n_train else ("validation" if i < n_train + n_val else "test")
        kind = ["sphere", "ellipsoid", "cuboid"][i % 3]
        radius = [5.5, 5.5, 5.5] if kind == "sphere" else [5.0, 6.0, 4.0]
        spacing = (1.0, 1.0, 1.0) if i % 2 == 0 else (1.0, 1.0, 2.0)
        noise = 0.25 if i % 3 == 0 else (0.4 if i % 3 == 1 else 0.55)
        image, mask, _ = phantom(kind, (24, 24, 24), spacing, "identity", radius, noise, seed + i)
        pairs.append((f"q04-{i:02}", role, image, mask))
    return pairs


def fit_bagged_ensemble(train_items, mode: str, *, seeds: tuple[int, ...]):
    """Fit K context models on bootstrap-resampled training volumes with distinct seeds."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("ensemble requires at least two distinct seeds")
    n = len(train_items)
    if n < 2:
        raise ValueError("bagged ensemble requires at least 2 training volumes")
    models = []
    for s in seeds:
        rng = np.random.default_rng(s)
        chosen = rng.integers(0, n, size=n)
        bag = ((train_items[idx][0], train_items[idx][1]) for idx in chosen)
        models.append(fit_context(bag, mode, seed=s))
    return tuple(models)


def run_q04(
    output,
    manifest_path=None,
    *,
    seed: int = 17,
    data_seed: int | None = None,
    ensemble_size: int = 5,
    threshold: float = 0.5,
    conformal_alpha: float = 0.10,
):
    if ensemble_size < 2:
        raise ValueError("ensemble_size must be >= 2")
    if not 0 < conformal_alpha < 1:
        raise ValueError("conformal_alpha must be in (0, 1)")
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
        toy = _synthetic_uncertainty_pairs(data_seed)
        source = "synthetic_phantoms_q04"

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

    ensemble_seeds = tuple(seed + i for i in range(ensemble_size))
    train_items = [(im, mask) for _, (_, _, im, mask) in pairs("train")]
    val_items = [(im, mask) for _, (_, _, im, mask) in pairs("validation")]
    test_items = list(pairs("test"))

    rows, cases = [], []
    calibrators_meta = {}
    for mode in ("2d", "3d"):
        models = fit_bagged_ensemble(train_items, mode, seeds=ensemble_seeds)
        calibrator = None
        if len(val_items) >= 2:
            v_refs, v_preds, v_sds = [], [], []
            for v_im, v_mask in val_items:
                m_probs = [predict_context_probs(m, v_im, mode).data for m in models]
                m_vols = [volume_ml(Volume(p >= threshold, v_im.affine)) for p in m_probs]
                ens_vol = volume_ml(Volume(np.mean(m_probs, axis=0) >= threshold, v_im.affine))
                v_refs.append(volume_ml(v_mask))
                v_preds.append(ens_vol)
                v_sds.append(float(np.std(m_vols, ddof=1)))
            calibrator = fit_conformal_volume_calibrator(
                v_refs, v_preds, v_sds, alpha=conformal_alpha
            )
            calibrators_meta[mode] = calibrator

        selected = []
        for i, (_, _, image, mask) in test_items:
            member_probs = [predict_context_probs(m, image, mode).data for m in models]
            member_vols = [
                volume_ml(Volume(p >= threshold, image.affine)) for p in member_probs
            ]
            mean_prob_vol = Volume(np.mean(member_probs, axis=0), image.affine)
            ens_mask = Volume(mean_prob_vol.data >= threshold, image.affine)

            comp = compare_masks(mask, ens_mask)
            vcal = voxel_calibration(mask, mean_prob_vol)
            interval = volume_interval(member_vols)
            ref_ml = comp["reference_ml"]
            range_covered = interval["range_low_ml"] <= ref_ml <= interval["range_high_ml"]
            pi95_covered = interval["pi95_low_ml"] <= ref_ml <= interval["pi95_high_ml"]

            conf_fields = {}
            if calibrator is not None:
                c_iv = apply_conformal_intervals(
                    comp["predicted_ml"], interval["member_volume_sd_ml"], calibrator
                )
                conf_fields = {
                    **c_iv,
                    "conformal_abs_covered": bool(c_iv["conformal_abs_low_ml"] <= ref_ml <= c_iv["conformal_abs_high_ml"]),
                    "conformal_bc_covered": bool(c_iv["conformal_bc_low_ml"] <= ref_ml <= c_iv["conformal_bc_high_ml"]),
                    "conformal_adaptive_covered": bool(c_iv["conformal_adaptive_low_ml"] <= ref_ml <= c_iv["conformal_adaptive_high_ml"]),
                }

            entry = {
                "case": f"test-{i:04}",
                "mode": mode,
                **comp,
                **vcal,
                **interval,
                "range_covered": bool(range_covered),
                "pi95_covered": bool(pi95_covered),
                **conf_fields,
            }
            cases.append(entry)
            selected.append(entry)

        abs_errs = np.asarray([r["absolute_error_ml"] for r in selected], dtype=float)
        sds = np.asarray([r["member_volume_sd_ml"] for r in selected], dtype=float)
        if len(selected) >= 3 and np.std(abs_errs) > 0 and np.std(sds) > 0:
            corr = float(stats.spearmanr(sds, abs_errs).statistic)
        else:
            corr = None
        dice_vals = [r["dice"] for r in selected if r["dice"] is not None]
        row = {
            "mode": mode,
            "n_val": len(val_items),
            "n_test": len(selected),
            "ensemble_size": ensemble_size,
            "mean_dice": float(np.mean(dice_vals)) if dice_vals else None,
            "mean_absolute_error_ml": float(abs_errs.mean()),
            "mean_signed_error_ml": float(np.mean([r["signed_error_ml"] for r in selected])),
            "mean_voxel_brier": float(np.mean([r["voxel_brier"] for r in selected])),
            "mean_voxel_ece": float(np.mean([r["voxel_ece"] for r in selected])),
            "mean_voxel_entropy": float(np.mean([r["mean_voxel_entropy"] for r in selected])),
            "case_range_coverage": float(np.mean([r["range_covered"] for r in selected])),
            "mean_range_width_ml": float(np.mean([r["range_width_ml"] for r in selected])),
            "case_pi95_coverage": float(np.mean([r["pi95_covered"] for r in selected])),
            "mean_pi95_width_ml": float(np.mean([r["pi95_width_ml"] for r in selected])),
            "conformal_target_coverage": float(1.0 - conformal_alpha) if calibrator else None,
            "conformal_abs_coverage": (
                float(np.mean([r["conformal_abs_covered"] for r in selected])) if calibrator else None
            ),
            "mean_conformal_abs_width_ml": (
                float(np.mean([r["conformal_abs_width_ml"] for r in selected])) if calibrator else None
            ),
            "conformal_bc_coverage": (
                float(np.mean([r["conformal_bc_covered"] for r in selected])) if calibrator else None
            ),
            "mean_conformal_bc_width_ml": (
                float(np.mean([r["conformal_bc_width_ml"] for r in selected])) if calibrator else None
            ),
            "conformal_adaptive_coverage": (
                float(np.mean([r["conformal_adaptive_covered"] for r in selected])) if calibrator else None
            ),
            "mean_conformal_adaptive_width_ml": (
                float(np.mean([r["conformal_adaptive_width_ml"] for r in selected])) if calibrator else None
            ),
            "spearman_sd_vs_abs_error": corr,
            "empty_masks": sum(r["status"] != "valid" for r in selected),
        }
        rows.append(row)

    config = {
        "experiment": "q04_ensemble_uncertainty",
        "source": source,
        "seed": seed,
        "data_seed": data_seed,
        "ensemble_seeds": list(ensemble_seeds),
        "threshold": threshold,
        "conformal_alpha": conformal_alpha,
        "conformal_calibrators": calibrators_meta,
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
    }
    limitations = [
        "Bagged classical 2-D/3-D context ensembles, not deep U-Net ensembles.",
        "Voxel calibration (Brier/ECE) and case-level volume interval coverage are distinct quantities reported separately.",
        "Split-conformal volumetric intervals are calibrated strictly on validation volumes and rely on exchangeability.",
        "No clinical uncertainty certification or patient-level validation.",
    ]
    if not manifest_path:
        limitations.append("Synthetic phantoms only; CT dataset not accessed.")
    write_run(
        output, config, rows, cases, hashes, perf_counter() - start, limitations,
        synthetic=not bool(manifest_path),
    )
    return rows
