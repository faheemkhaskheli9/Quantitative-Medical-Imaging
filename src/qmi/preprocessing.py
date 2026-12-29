"""World-coordinate resampling and classical baseline."""
import numpy as np
from scipy.ndimage import affine_transform, label

from .geometry import Volume, binary_array


def resample(source: Volume, target_shape, target_affine, *, is_mask=False):
    target = Volume(np.zeros(target_shape), target_affine)
    mapping = np.linalg.solve(source.affine, target.affine)
    data = binary_array(source.data).astype(float) if is_mask else source.data.astype(float)
    output = affine_transform(
        data, mapping[:3, :3], offset=mapping[:3, 3],
        output_shape=target.data.shape, order=0 if is_mask else 1,
        mode="constant", cval=0., prefilter=False,
    )
    return Volume(output > .5 if is_mask else output, target.affine)


def threshold_largest(image: Volume, threshold: float = .5):
    labels, n = label(image.data >= threshold)
    if not n:
        return Volume(np.zeros_like(image.data, dtype=bool), image.affine)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return Volume(labels == counts.argmax(), image.affine)
