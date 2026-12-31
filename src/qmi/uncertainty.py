"""Q04: multi-seed ensemble volumetric uncertainty and voxel calibration (QMI-013).

Separately reports:
1. Voxel-level probability calibration (Brier score, 10-bin ECE, mean binary entropy), and
2. Case-level volumetric prediction intervals (ensemble range and 95% Student-t interval
   coverage, width in mL, and Spearman rank correlation with absolute volume error).
"""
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
    # Prediction interval for a new draw around the ensemble mean: sd * sqrt(1 + 1/k)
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


def _synthetic_uncertainty_pairs(seed: int, n_train: int = 12, n_test: int = 12):
    pairs = []
    total = n_train + n_test
    for i in range(total):
        role = "train" if i < n_train else "test"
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
):
    if ensemble_size < 2:
        raise ValueError("ensemble_size must be >= 2")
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
    test_items = list(pairs("test"))

    rows, cases = [], []
    for mode in ("2d", "3d"):
        models = fit_bagged_ensemble(train_items, mode, seeds=ensemble_seeds)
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

            entry = {
                "case": f"test-{i:04}",
                "mode": mode,
                **comp,
                **vcal,
                **interval,
                "range_covered": bool(range_covered),
                "pi95_covered": bool(pi95_covered),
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
        rows.append({
            "mode": mode,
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
            "spearman_sd_vs_abs_error": corr,
            "empty_masks": sum(r["status"] != "valid" for r in selected),
        })

    config = {
        "experiment": "q04_ensemble_uncertainty",
        "source": source,
        "seed": seed,
        "data_seed": data_seed,
        "ensemble_seeds": list(ensemble_seeds),
        "threshold": threshold,
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
    }
    limitations = [
        "Bagged classical 2-D/3-D context ensembles, not deep U-Net ensembles.",
        "Voxel calibration (Brier/ECE) and case-level volume interval coverage are distinct quantities reported separately.",
        "Small-ensemble Student-t intervals are approximate and can under-cover under systematic volumetric bias.",
        "No clinical uncertainty certification or patient-level validation.",
    ]
    if not manifest_path:
        limitations.append("Synthetic phantoms only; CT dataset not accessed.")
    write_run(
        output, config, rows, cases, hashes, perf_counter() - start, limitations,
        synthetic=not bool(manifest_path),
    )
    return rows
