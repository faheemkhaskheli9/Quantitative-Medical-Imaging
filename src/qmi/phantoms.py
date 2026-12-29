"""Analytic digital phantoms sampled at voxel centers."""

import numpy as np

from .geometry import Volume


def centered_affine(shape, spacing, orientation="identity"):
    shape, spacing = np.asarray(shape), np.asarray(spacing, dtype=float)
    if (shape.shape != (3,) or spacing.shape != (3,)
            or np.any(shape <= 0) or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError("positive 3-D shape/spacing required")
    rotations = {
        "identity": np.eye(3),
        "permuted_flipped": np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., -1.]]),
    }
    if orientation not in rotations:
        raise ValueError("unknown orientation")
    a = np.eye(4)
    a[:3, :3] = rotations[orientation] @ np.diag(spacing)
    a[:3, 3] = -a[:3, :3] @ ((shape - 1) / 2)
    return a


def phantom(kind, shape, spacing, orientation, radii_mm, noise_std=0., seed=0):
    """Return image, binary mask, continuous analytic volume (mL)."""
    radii = np.asarray(radii_mm, dtype=float)
    if radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("positive finite radii required")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    a = centered_affine(shape, spacing, orientation)
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = ijk @ a[:3, :3].T + a[:3, 3]
    if kind == "sphere":
        if not np.allclose(radii, radii[0]):
            raise ValueError("sphere radii must agree")
        mask = np.sum((xyz / radii) ** 2, axis=1) <= 1
        truth = 4 * np.pi * np.prod(radii) / 3
    elif kind == "ellipsoid":
        mask = np.sum((xyz / radii) ** 2, axis=1) <= 1
        truth = 4 * np.pi * np.prod(radii) / 3
    elif kind == "cuboid":
        mask = np.all(np.abs(xyz) <= radii, axis=1)
        truth = 8 * np.prod(radii)
    else:
        raise ValueError("unsupported phantom")
    mask = mask.reshape(shape)
    # Reject clipped phantoms: continuous truth would otherwise refer to another ROI.
    if not mask.any() or any(np.take(mask, [0, -1], axis=i).any() for i in range(3)):
        raise ValueError("phantom empty or reaches field-of-view edge")
    rng = np.random.default_rng(seed)
    image = mask.astype(float) + rng.normal(0, noise_std, size=shape)
    return Volume(image, a), Volume(mask, a), float(truth / 1000)
