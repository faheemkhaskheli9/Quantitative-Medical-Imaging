"""Q08: Multi-scanner radiomics harmonization and train/test leakage audit.

Extracts 3-D first-order and GLCM radiomics features (``extract_radiomics``) from
deterministic synthetic phantoms imaged across three simulated scanners with distinct
intensity gain, offset, noise, and slice-spacing characteristics, plus two biological
lesion phenotypes (``benign`` vs. ``malignant``).

Compares four harmonization pipelines on a held-out subject split:
  1. ``unharmonized``: raw radiomic features
  2. ``train_only_zscore``: per-scanner standardization fitted strictly on train
  3. ``train_only_combat``: empirical-Bayes location/scale ComBat fitted strictly on train
  4. ``leaky_full_cohort_combat``: negative control fitting ComBat on train + test combined

Reports scanner batch-effect removal (``scanner_auroc``, lower is better), biological
signal preservation (``biology_auroc``, higher is better), and within-scanner rank
preservation separately. Research software only; not clinical radiomics validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .geometry import Volume
from .phantoms import phantom
from .radiomics import FEATURE_NAMES, extract_radiomics
from .reporting import array_hash, write_run


@dataclass(frozen=True)
class ComBatHarmonizer:
    """Empirical-Bayes location/scale ComBat harmonizer (Johnson et al. 2007)."""

    grand_mean: np.ndarray
    pooled_std: np.ndarray
    gamma_star: dict[str, np.ndarray]
    delta_star: dict[str, np.ndarray]

    @classmethod
    def fit(cls, x: np.ndarray, batches: tuple[str, ...] | np.ndarray) -> ComBatHarmonizer:
        arr = np.asarray(x, dtype=float)
        b_arr = np.asarray(batches)
        if arr.ndim != 2 or len(arr) != len(b_arr) or not np.isfinite(arr).all():
            raise ValueError("ComBatHarmonizer.fit requires finite 2-D features and matching batches")

        grand_mean = arr.mean(axis=0)
        pooled_std = np.where(arr.std(axis=0) > 1e-8, arr.std(axis=0), 1.0)
        z = (arr - grand_mean) / pooled_std

        unique_batches = sorted(set(b_arr.tolist()))
        gamma_hat: dict[str, np.ndarray] = {}
        delta_hat: dict[str, np.ndarray] = {}
        batch_n: dict[str, int] = {}

        for b in unique_batches:
            zb = z[b_arr == b]
            batch_n[b] = len(zb)
            gamma_hat[b] = zb.mean(axis=0)
            var_b = zb.var(axis=0, ddof=1) if len(zb) > 1 else np.ones(arr.shape[1])
            delta_hat[b] = np.maximum(var_b, 1e-3)

        # Empirical-Bayes shrinkage across features within each batch
        gamma_star: dict[str, np.ndarray] = {}
        delta_star: dict[str, np.ndarray] = {}
        for b in unique_batches:
            g = gamma_hat[b]
            d = delta_hat[b]
            n_b = float(batch_n[b])
            gamma_bar = float(np.mean(g))
            tau2 = float(np.var(g, ddof=1)) if len(g) > 1 else 1.0
            tau2 = max(tau2, 1e-4)

            # Method-of-moments inverse-gamma prior for scale parameters
            m_d = float(np.mean(d))
            v_d = float(np.var(d, ddof=1)) if len(d) > 1 else 0.1
            v_d = max(v_d, 1e-4)
            lam = (m_d ** 2 + 2.0 * v_d) / v_d
            theta = (m_d ** 3 + m_d * v_d) / v_d

            # Posterior shrinkage (one-step EB update)
            g_post = (n_b * tau2 * g + d * gamma_bar) / (n_b * tau2 + d)
            zb = z[b_arr == b]
            ss = np.sum((zb - g_post) ** 2, axis=0)
            d_post = (theta + 0.5 * ss) / (0.5 * n_b + lam - 1.0)
            gamma_star[b] = g_post
            delta_star[b] = np.maximum(d_post, 1e-3)

        return cls(
            grand_mean=grand_mean,
            pooled_std=pooled_std,
            gamma_star=gamma_star,
            delta_star=delta_star,
        )

    def transform(self, x: np.ndarray, batches: tuple[str, ...] | np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        b_arr = np.asarray(batches)
        z = (arr - self.grand_mean) / self.pooled_std
        out = np.empty_like(z)
        for i, b in enumerate(b_arr):
            if b in self.gamma_star:
                out[i] = (z[i] - self.gamma_star[b]) / np.sqrt(self.delta_star[b])
            else:
                out[i] = z[i]
        return out * self.pooled_std + self.grand_mean


def _generate_multisite_cohort(
    seed: int,
    role: str,
    *,
    per_scanner: int = 18,
    imbalance_test: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Generate deterministic 3-scanner digital phantom radiomics cohort."""
    rng = np.random.default_rng(seed)
    scanners = [
        ("scanner_a", 1.00, 0.00, 0.06, (1.0, 1.0, 1.0)),
        ("scanner_b", 1.38, 0.28, 0.10, (1.0, 1.0, 1.0)),
        ("scanner_c", 0.78, -0.14, 0.12, (1.0, 1.0, 1.4)),
    ]
    feats, labels, batches, ids = [], [], [], []
    idx = 0
    for s_idx, (sname, gain, offset, sigma, spacing) in enumerate(scanners):
        for k in range(per_scanner):
            if imbalance_test and sname == "scanner_b":
                y = 1 if k < int(round(per_scanner * 0.78)) else 0
            elif imbalance_test and sname == "scanner_c":
                y = 1 if k < int(round(per_scanner * 0.22)) else 0
            else:
                y = k % 2
            radius = float(rng.uniform(4.4, 5.2) if y == 1 else rng.uniform(3.8, 4.5))
            img, mask, _ = phantom(
                "sphere",
                (20, 20, 20),
                spacing,
                "identity",
                (radius, radius, radius),
                noise_std=0.0,
                seed=seed * 100 + s_idx * 50 + k,
            )
            data = np.asarray(img.data, dtype=float).copy()
            m_bool = mask.data > 0
            # Biological phenotype: malignant lesions have higher contrast and internal texture
            if y == 1:
                yy, xx, zz = np.indices(data.shape)
                texture = 0.14 * np.sin(0.9 * xx + 0.7 * yy) * np.cos(0.8 * zz)
                data[m_bool] = data[m_bool] * 1.28 + 0.18 + texture[m_bool]
            else:
                data[m_bool] = data[m_bool] * 0.92

            # Scanner acquisition physics: gain, offset, and scanner noise
            data = data * gain + offset + rng.normal(0.0, sigma, size=data.shape)
            vol_img = Volume(data, img.affine, img.units)
            rec = extract_radiomics(vol_img, mask, discretization="fixed_bin_width", bin_width=0.15)
            feats.append([float(rec[name]) for name in FEATURE_NAMES])
            labels.append(int(y))
            batches.append(sname)
            ids.append(f"{role}-{sname}-{idx:04d}")
            idx += 1

    return np.asarray(feats, dtype=float), np.asarray(labels, dtype=int), tuple(batches), tuple(ids)


def _fit_transform_zscore(
    x_tr: np.ndarray, b_tr: tuple[str, ...], x_te: np.ndarray, b_te: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    b_tr_arr = np.asarray(b_tr)
    b_te_arr = np.asarray(b_te)
    stats = {}
    for b in sorted(set(b_tr)):
        sub = x_tr[b_tr_arr == b]
        mu = sub.mean(axis=0)
        sd = np.where(sub.std(axis=0) > 1e-8, sub.std(axis=0), 1.0)
        stats[b] = (mu, sd)
    g_mu = x_tr.mean(axis=0)
    g_sd = np.where(x_tr.std(axis=0) > 1e-8, x_tr.std(axis=0), 1.0)

    def apply(arr, b_arr):
        out = np.empty_like(arr)
        for i, b in enumerate(b_arr):
            mu, sd = stats.get(b, (g_mu, g_sd))
            out[i] = (arr[i] - mu) / sd
        return out

    return apply(x_tr, b_tr_arr), apply(x_te, b_te_arr)


def _evaluate_harmonized(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    b_tr: tuple[str, ...],
    x_te: np.ndarray,
    y_te: np.ndarray,
    b_te: tuple[str, ...],
    x_te_raw: np.ndarray,
    *,
    seed: int,
) -> dict[str, float]:
    scaler = StandardScaler().fit(x_tr)
    z_tr = scaler.transform(x_tr)
    z_te = scaler.transform(x_te)

    # 1. Scanner discriminability (lower AUROC => better batch-effect removal)
    scanner_clf = LogisticRegression(max_iter=500, random_state=seed).fit(z_tr, list(b_tr))
    scanner_probs = scanner_clf.predict_proba(z_te)
    scanner_auroc = float(roc_auc_score(list(b_te), scanner_probs, multi_class="ovr", labels=scanner_clf.classes_))

    # 2. Biological signal preservation (higher AUROC => better lesion separation)
    bio_clf = LogisticRegression(max_iter=500, random_state=seed).fit(z_tr, y_tr)
    bio_probs = bio_clf.predict_proba(z_te)[:, 1]
    bio_auroc = float(roc_auc_score(y_te, bio_probs))

    # 3. Within-scanner rank preservation vs. raw features
    b_te_arr = np.asarray(b_te)
    corrs = []
    for b in sorted(set(b_te)):
        m = b_te_arr == b
        for f_idx in range(x_te.shape[1]):
            a = x_te_raw[m, f_idx]
            c = x_te[m, f_idx]
            if np.std(a) > 1e-12 and np.std(c) > 1e-12:
                val = spearmanr(a, c).statistic
                if np.isfinite(val):
                    corrs.append(float(val))
    rank_corr = float(np.mean(corrs)) if corrs else 1.0

    # 4. Mean pairwise L2 distance between scanner centroids in standardized space
    centroids = [z_te[b_te_arr == b].mean(axis=0) for b in sorted(set(b_te))]
    dists = [
        float(np.linalg.norm(centroids[i] - centroids[j]))
        for i in range(len(centroids))
        for j in range(i + 1, len(centroids))
    ]
    centroid_shift = float(np.mean(dists)) if dists else 0.0

    return {
        "scanner_auroc": scanner_auroc,
        "biology_auroc": bio_auroc,
        "within_scanner_rank_corr": rank_corr,
        "mean_cross_scanner_shift": centroid_shift,
        "bio_probs": bio_probs,
    }


def run_q08(output, *, seed: int = 23, per_scanner_train: int = 16, per_scanner_test: int = 14) -> list[dict]:
    """Run Q08 multi-scanner radiomics harmonization and train/test leakage audit."""
    t0 = perf_counter()
    x_tr, y_tr, b_tr, _ = _generate_multisite_cohort(seed, "train", per_scanner=per_scanner_train, imbalance_test=False)
    x_te, y_te, b_te, te_ids = _generate_multisite_cohort(seed + 100, "test", per_scanner=per_scanner_test, imbalance_test=True)

    # 1. Unharmonized
    h_unharm = (x_tr, x_te, False)
    # 2. Train-only per-scanner z-score
    z_tr, z_te = _fit_transform_zscore(x_tr, b_tr, x_te, b_te)
    h_zscore = (z_tr, z_te, False)
    # 3. Train-only ComBat
    combat_tr = ComBatHarmonizer.fit(x_tr, b_tr)
    h_combat = (combat_tr.transform(x_tr, b_tr), combat_tr.transform(x_te, b_te), False)
    # 4. Intentionally leaky negative control: ComBat fitted on train + test combined
    x_all = np.vstack([x_tr, x_te])
    b_all = b_tr + b_te
    combat_leaky = ComBatHarmonizer.fit(x_all, b_all)
    h_leaky = (combat_leaky.transform(x_tr, b_tr), combat_leaky.transform(x_te, b_te), True)

    pipelines = (
        ("unharmonized", *h_unharm),
        ("train_only_zscore", *h_zscore),
        ("train_only_combat", *h_combat),
        ("leaky_full_cohort_combat", *h_leaky),
    )

    rows: list[dict] = []
    cases: list[dict] = []
    eval_cache: dict[str, dict] = {}

    for name, hx_tr, hx_te, is_leaky in pipelines:
        res = _evaluate_harmonized(hx_tr, y_tr, b_tr, hx_te, y_te, b_te, x_te, seed=seed)
        eval_cache[name] = res
        for i in range(len(y_te)):
            cases.append({
                "method": name,
                "case": te_ids[i],
                "scanner": b_te[i],
                "label": int(y_te[i]),
                "pred_prob": float(res["bio_probs"][i]),
                "leakage_control": is_leaky,
            })

    ref_bio = eval_cache["train_only_combat"]["biology_auroc"]
    ref_scan = eval_cache["unharmonized"]["scanner_auroc"]
    for name, _, _, is_leaky in pipelines:
        res = eval_cache[name]
        rows.append({
            "method": name,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_features": len(FEATURE_NAMES),
            "leakage_control": is_leaky,
            "scanner_auroc": res["scanner_auroc"],
            "scanner_auroc_reduction": float(ref_scan - res["scanner_auroc"]),
            "biology_auroc": res["biology_auroc"],
            "delta_bio_auroc_vs_train_combat": float(res["biology_auroc"] - ref_bio),
            "within_scanner_rank_corr": res["within_scanner_rank_corr"],
            "mean_cross_scanner_shift": res["mean_cross_scanner_shift"],
        })

    config = {
        "benchmark": "q08_multisite_harmonization",
        "seed": seed,
        "per_scanner_train": per_scanner_train,
        "per_scanner_test": per_scanner_test,
        "features": list(FEATURE_NAMES),
    }
    input_hashes = {
        "train_features": array_hash(x_tr),
        "train_labels": array_hash(y_tr),
        "test_features": array_hash(x_te),
        "test_labels": array_hash(y_te),
    }
    limitations = [
        "Synthetic 3-scanner digital phantom radiomics cohort only; not clinical multi-center CT/MRI scans.",
        "leaky_full_cohort_combat is an intentional negative control illustrating train/test leakage when harmonizing before splitting.",
        "Lower scanner_auroc indicates better batch removal only when paired with preserved biology_auroc and within_scanner_rank_corr.",
    ]
    write_run(output, config, rows, cases, input_hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
