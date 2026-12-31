"""Small learned 2-D/3-D context baselines, not U-Nets."""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .geometry import Volume, binary_array


def features(volume, mode, sigma_mm=1.5):
    if mode not in {"2d", "3d"}:
        raise ValueError("mode must be 2d or 3d")
    sigma = sigma_mm / volume.spacing_mm
    # Compare context on the native grid; 2-D processes array slices independently.
    if mode == "2d":
        sigma[2] = 0.
    a = volume.data.astype(float)
    smoothed = gaussian_filter(a, sigma=sigma)
    variance = np.maximum(gaussian_filter(a * a, sigma=sigma) - smoothed**2, 0.)
    return np.stack([a, smoothed, np.sqrt(variance)], axis=-1)


def fit_context(train_pairs, mode, seed=17, max_per_class=1500):
    rng = np.random.default_rng(seed)
    xx, yy = [], []
    for image, mask in train_pairs:
        if not image.aligned(mask):
            raise ValueError("mask geometry mismatch")
        y = binary_array(mask.data).ravel()
        x = features(image, mode).reshape(-1, 3)
        for label in (False, True):
            idx = np.flatnonzero(y == label)
            if not len(idx):
                continue
            chosen = rng.choice(idx, min(max_per_class, len(idx)), replace=False)
            xx.append(x[chosen])
            yy.append(y[chosen])
    if not xx or len(np.unique(np.concatenate(yy))) != 2:
        raise ValueError("training requires both voxel classes")
    return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed)).fit(
        np.concatenate(xx), np.concatenate(yy)
    )


def predict_context_probs(model, volume, mode):
    probs = model.predict_proba(features(volume, mode).reshape(-1, 3))[:, 1]
    return Volume(probs.reshape(volume.data.shape), volume.affine)


def predict_context(model, volume, mode, threshold=.5):
    probs = predict_context_probs(model, volume, mode)
    return Volume(probs.data >= threshold, volume.affine)
