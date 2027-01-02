"""Train on complete volumes and evaluate physical errors on separate volumes."""
from time import perf_counter

import numpy as np

from .datasets import file_sha256, load_pair, read_manifest
from .phantoms import phantom
from .quantification import compare_masks
from .reporting import array_hash, write_run
from .segmentation import fit_context, predict_context
from .unet import fit_unet, predict_unet, require_torch, torch_available


def synthetic_pairs(seed):
    pairs = []
    for i in range(15):
        role = "train" if i < 9 else ("validation" if i < 12 else "test")
        kind = ["sphere", "ellipsoid", "cuboid"][i % 3]
        radius = [5.5, 5.5, 5.5] if kind == "sphere" else [5., 6., 4.]
        spacing = (1., 1., 1.) if i % 2 == 0 else (1., 1., 2.)
        image, mask, _ = phantom(kind, (24, 24, 24), spacing, "identity",
                                  radius, .35, seed + i)
        pairs.append((f"toy-{i:02}", role, image, mask))
    return pairs


def _resolve_backend(backend: str, fallback_to_classical: bool) -> tuple[str, str | None]:
    if backend not in {"classical", "unet", "auto"}:
        raise ValueError("backend must be classical, unet, or auto")
    if backend == "classical":
        return "classical", None
    if torch_available():
        return "unet", None
    if backend == "auto" or fallback_to_classical:
        return "classical", "PyTorch not installed; fell back to classical context classifiers."
    require_torch()
    return "unet", None  # pragma: no cover


def run_segment(
    output,
    manifest_path=None,
    seed=17,
    *,
    data_seed=None,
    backend="classical",
    fallback_to_classical=False,
    unet_epochs=8,
    patch_size=(16, 16, 16),
):
    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    effective_backend, fallback_note = _resolve_backend(backend, fallback_to_classical)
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
    experiment_name = "q02_unet_pilot" if effective_backend == "unet" else "q02_context_pilot"
    config = {
        "experiment": experiment_name,
        "source": source,
        "seed": seed,
        "data_seed": data_seed,
        "threshold": .5,
        "modes": ["2d", "3d"],
        "requested_backend": backend,
        "effective_backend": effective_backend,
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
    }
    if effective_backend == "unet":
        config["unet_epochs"] = int(unet_epochs)
        config["patch_size"] = list(patch_size)
    rows, cases = [], []
    hashes = {}
    for i, (_, role, im, mask) in pairs():
        # Do not export source identifiers or paths in results.
        key = f"{role}-{i:04}"
        hashes[key + "-image"] = array_hash(im.data)
        hashes[key + "-mask"] = array_hash(mask.data)
        hashes[key + "-affine"] = array_hash(im.affine)
    for mode in config["modes"]:
        train = ((im, mask) for _, (_, _, im, mask) in pairs("train"))
        if effective_backend == "unet":
            model = fit_unet(train, mode, seed=seed, epochs=unet_epochs, patch_size=patch_size)
        else:
            model = fit_context(train, mode, seed)
        for i, (_, role, image, mask) in pairs("test"):
            prediction = (
                predict_unet(model, image)
                if effective_backend == "unet"
                else predict_context(model, image, mode)
            )
            cases.append({"case": f"test-{i:04}", "mode": mode,
                          **compare_masks(mask, prediction)})
        selected = [r for r in cases if r["mode"] == mode]
        dice = [r["dice"] for r in selected if r["dice"] is not None]
        rows.append({"mode": mode, "n_test": len(selected),
                     "mean_dice": float(np.mean(dice)) if dice else None,
                     "mean_absolute_error_ml": float(np.mean([r["absolute_error_ml"] for r in selected])),
                     "mean_signed_error_ml": float(np.mean([r["signed_error_ml"] for r in selected])),
                     "empty_masks": sum(r["status"] != "valid" for r in selected)})
    limitations = (
        ["Compact 2-D/patch-3-D U-Net baselines trained with a small compute budget; not clinical nnU-Net."]
        if effective_backend == "unet"
        else ["Classical context logistic classifiers, not 2D/3D U-Nets."]
    )
    if fallback_note:
        limitations.append(fallback_note)
    limitations.extend([
        "Fixed .5 threshold, no hyperparameter selection or multi-seed intervals.",
        "No clinical outcome or safety validation.",
    ])
    if not manifest_path:
        limitations.append("Synthetic phantoms only; CT dataset not accessed.")
    write_run(output, config, rows, cases, hashes, perf_counter() - start, limitations, synthetic=not bool(manifest_path))
    return rows

