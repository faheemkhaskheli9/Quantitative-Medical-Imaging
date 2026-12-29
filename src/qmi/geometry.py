"""Validated 3-D array geometry in millimetres."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Volume:
    data: np.ndarray
    affine: np.ndarray
    units: str = "mm"

    def __post_init__(self):
        data = np.asarray(self.data)
        a = np.asarray(self.affine, dtype=float)
        if data.ndim != 3 or 0 in data.shape or not np.isfinite(data).all():
            raise ValueError("data must be a finite nonempty 3-D array")
        if self.units != "mm":
            raise ValueError("physical units must be explicitly mm")
        if (a.shape != (4, 4) or not np.isfinite(a).all()
                or not np.allclose(a[3], [0, 0, 0, 1], rtol=0, atol=1e-12)):
            raise ValueError("affine must be a finite homogeneous 4x4 matrix")
        if np.linalg.matrix_rank(a[:3, :3]) != 3:
            raise ValueError("affine spatial transform is singular")
        object.__setattr__(self, "data", data.copy())
        object.__setattr__(self, "affine", a.copy())

    @property
    def spacing_mm(self):
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def voxel_volume_mm3(self):
        return float(abs(np.linalg.det(self.affine[:3, :3])))

    def world(self, indices):
        return np.asarray(indices) @ self.affine[:3, :3].T + self.affine[:3, 3]

    def aligned(self, other):
        return self.data.shape == other.data.shape and np.allclose(
            self.affine, other.affine, rtol=0, atol=1e-8
        )


def binary_array(data):
    a = np.asarray(data)
    if not np.isin(a, [0, 1]).all():
        raise ValueError("mask must contain only binary voxels")
    return a.astype(bool)
