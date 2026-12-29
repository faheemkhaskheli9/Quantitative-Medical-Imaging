"""Measurement in physical coordinates; empty quantities are explicit."""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .geometry import Volume, binary_array


def volume_ml(mask: Volume) -> float:
    return float(binary_array(mask.data).sum() * mask.voxel_volume_mm3 / 1000)


def centroid_mm(mask: Volume):
    points = np.argwhere(binary_array(mask.data))
    return None if not len(points) else mask.world(points.mean(axis=0)).tolist()


def compare_masks(reference: Volume, prediction: Volume):
    if not reference.aligned(prediction):
        raise ValueError("image masks are not aligned in physical space")
    a, b = binary_array(reference.data), binary_array(prediction.data)
    n = int(a.sum() + b.sum())
    va, vb = volume_ml(reference), volume_ml(prediction)
    result = {
        "reference_ml": va, "predicted_ml": vb, "signed_error_ml": vb - va,
        "absolute_error_ml": abs(vb - va),
        "relative_error": (vb - va) / va if va else None,
        "dice": float(2 * (a & b).sum() / n) if n else None,
        "hd95_boundary_centers_mm": None,
        "centroid_error_mm": None,
        "status": "valid" if a.any() and b.any() else "empty_mask",
    }
    if a.any() and b.any():
        # Distance between boundary voxel centers, not continuous mesh surfaces.
        pa = reference.world(np.argwhere(a & ~binary_erosion(a)))
        pb = prediction.world(np.argwhere(b & ~binary_erosion(b)))
        d_ab = cKDTree(pb).query(pa)[0]
        d_ba = cKDTree(pa).query(pb)[0]
        result["hd95_boundary_centers_mm"] = float(
            max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))
        )
        result["centroid_error_mm"] = float(
            np.linalg.norm(np.asarray(centroid_mm(reference)) - centroid_mm(prediction))
        )
    return result
