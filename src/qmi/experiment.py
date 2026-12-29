"""Offline digital-phantom Q01 pilot, not clinical validation."""
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .geometry import Volume
from .phantoms import centered_affine, phantom
from .preprocessing import resample, threshold_largest
from .quantification import compare_masks, volume_ml
from .reporting import array_hash, write_run

DEFAULT_CONFIG = {
    "experiment": "q01", "profile": "toy", "seed": 17,
    "shape": [32, 32, 32], "working_shape": [40, 40, 40],
    "spacings_mm": [[1., 1., 1.], [1., 1., 2.]],
    "orientations": ["identity", "permuted_flipped"], "noise_std": [0., .15],
    "radii_mm": {"sphere": [6., 6., 6.], "ellipsoid": [5., 7., 4.], "cuboid": [5., 6., 4.]},
    "working_spacing_mm": [1., 1., 1.], "threshold": .5,
}


def run(output: Path, config=None):
    config = DEFAULT_CONFIG.copy() if config is None else config
    t0 = perf_counter()
    cases, hashes = [], {}
    combos = product(config["radii_mm"], config["spacings_mm"],
                     config["orientations"], config["noise_std"])
    for idx, (kind, spacing, orientation, noise) in enumerate(combos):
        image, truth, analytic = phantom(
            kind, config["shape"], spacing, orientation, config["radii_mm"][kind],
            noise, config["seed"] + idx,
        )
        cid = f"{kind}-{idx:03d}"
        hashes[cid] = array_hash(np.stack([image.data, truth.data]))
        hashes[cid + "-affine"] = array_hash(image.affine)
        target_a = centered_affine(config["working_shape"], config["working_spacing_mm"])
        native = threshold_largest(image, config["threshold"])
        working_truth = resample(truth, config["working_shape"], target_a, is_mask=True)
        working = resample(image, config["working_shape"], target_a)
        restored = resample(threshold_largest(working, config["threshold"]),
                            image.data.shape, image.affine, is_mask=True)
        restored_truth = resample(working_truth, truth.data.shape, truth.affine, is_mask=True)
        for method, prediction in [("native", native), ("resample_restore", restored),
                                   ("mask_roundtrip_control", restored_truth)]:
            row = {
                "case": cid, "shape": kind, "spacing_mm": "/".join(map(str, spacing)),
                "orientation": orientation, "noise_std": noise, "method": method,
                "analytic_ml": analytic, "rasterized_ml": volume_ml(truth),
                "working_truth_ml": volume_ml(working_truth),
                "analytic_rasterization_bias_ml": volume_ml(truth) - analytic,
                "naive_voxel_count_ml_assuming_1mm3": float(prediction.data.sum() / 1000),
                "analytic_prediction_bias_ml": volume_ml(prediction) - analytic,
            }
            row.update(compare_masks(truth, prediction))
            cases.append(row)
    # Exact equal-Dice counterexample: remove 4 vs add 6 from a 12-voxel ROI.
    a = np.zeros((6, 6, 6), bool)
    a[1:3, 1:3, 1:4] = True
    b, c = a.copy(), a.copy()
    b[1, 1:3, 1:3] = False
    c[3, 1:3, 1:4] = True
    affine = np.diag([1., 1., 2., 1.])
    for method, pred in [("matched_dice_erosion", b), ("matched_dice_dilation", c)]:
        cases.append({"case": "matched-dice-control", "method": method,
                      **compare_masks(Volume(a, affine), Volume(pred, affine))})
    metrics = []
    for method in sorted({c["method"] for c in cases}):
        rows = [r for r in cases if r["method"] == method]
        metrics.append({
            "method": method, "n": len(rows),
            "mean_absolute_error_ml": float(np.mean([r["absolute_error_ml"] for r in rows])),
            "mean_signed_error_ml": float(np.mean([r["signed_error_ml"] for r in rows])),
            "invalid_surface_n": sum(r["status"] != "valid" for r in rows),
        })
    write_run(output, config, metrics, cases, hashes, perf_counter() - t0, [
        "Synthetic voxel-center phantoms only; no patient or scanner evidence.",
        "HD95 uses boundary voxel centers, not continuous surface distances.",
        "No independent CT cohort, uncertainty intervals or reference-method reproduction yet.",
    ])
    return metrics
