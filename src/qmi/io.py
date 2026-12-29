"""Conservative local medical image adapters. No automatic data downloads."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Volume


def load_nifti(path: Path, *, max_voxels=None):
    """Load a 3-D NIfTI with a declared physical transform into millimetres."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError("Install the 'imaging' extra for NIfTI support") from exc
    img = nib.load(str(path))
    if len(img.shape) != 3:
        raise ValueError("only single 3-D NIfTI volumes are supported")
    if max_voxels is not None and np.prod(img.shape, dtype=np.int64) > max_voxels:
        raise ValueError("NIfTI volume exceeds pilot voxel budget")
    spatial_unit, _ = img.header.get_xyzt_units()
    scales = {"mm": 1., "meter": 1000., "micron": .001}
    if spatial_unit not in scales:
        raise ValueError("NIfTI spatial units unknown; do not assume millimetres")
    sform, scode = img.header.get_sform(coded=True)
    qform, qcode = img.header.get_qform(coded=True)
    if not (scode or qcode):
        raise ValueError("NIfTI has no coded physical transform")
    if scode and qcode and not np.allclose(sform, qform, rtol=0, atol=1e-3):
        raise ValueError("conflicting NIfTI qform/sform; resolve source geometry")
    affine = np.asarray(sform if scode else qform, float).copy()
    affine[:3] *= scales[spatial_unit]
    return Volume(img.get_fdata(dtype=np.float32), affine)


@dataclass(frozen=True)
class CTSlice:
    pixels: np.ndarray
    orientation: tuple[float, ...]
    position: tuple[float, ...]
    spacing: tuple[float, ...]
    slope: float
    intercept: float


def stack_ct(slices: list[CTSlice]):
    """Stack parallel, equally spaced classic CT slices and convert LPS to RAS."""
    if len(slices) < 2:
        raise ValueError("at least two slices required for physical slice spacing")
    first = slices[0]
    orient = np.asarray(first.orientation, float)
    spacing = np.asarray(first.spacing, float)
    if orient.shape != (6,) or spacing.shape != (2,) or not np.isfinite(orient).all():
        raise ValueError("invalid CT orientation/spacing")
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("invalid pixel spacing")
    row, column = orient[:3], orient[3:]
    if not np.allclose([row @ row, column @ column, row @ column], [1, 1, 0], atol=1e-5):
        raise ValueError("invalid direction cosines")
    normal = np.cross(row, column)
    positions = np.asarray([s.position for s in slices], float)
    if positions.shape != (len(slices), 3) or not np.isfinite(positions).all():
        raise ValueError("invalid slice positions")
    order = np.argsort(positions @ normal)
    sorted_pos = positions[order]
    differences = np.diff(sorted_pos, axis=0)
    step = differences @ normal
    if np.any(step <= 1e-5) or not np.allclose(step, step[0], rtol=1e-4, atol=1e-4):
        raise ValueError("duplicate or irregular slice spacing")
    if not np.allclose(differences, step[:, None] * normal, atol=1e-3, rtol=0):
        raise ValueError("nonparallel/tilted slices unsupported")
    planes = []
    for i in order:
        s = slices[i]
        if (np.asarray(s.pixels).ndim != 2 or s.pixels.shape != first.pixels.shape
                or not np.allclose(s.orientation, orient, rtol=0, atol=1e-5)
                or not np.allclose(s.spacing, spacing, rtol=0, atol=1e-5)):
            raise ValueError("inconsistent CT slice geometry")
        if not np.isfinite([s.slope, s.intercept]).all() or s.slope == 0:
            raise ValueError("invalid rescale slope/intercept")
        planes.append(np.asarray(s.pixels, float) * s.slope + s.intercept)
    # Array indexing is (row, column, slice), not DICOM column,row.
    affine = np.eye(4)
    affine[:3, 0] = column * spacing[0]
    affine[:3, 1] = row * spacing[1]
    affine[:3, 2] = normal * step[0]
    affine[:3, 3] = sorted_pos[0]
    lps_to_ras = np.diag([-1., -1., 1., 1.])
    return Volume(np.stack(planes, axis=2), lps_to_ras @ affine)


def load_ct_series(paths: list[Path]):
    """Read an authorized single-frame CT series with explicitly declared HU."""
    try:
        import pydicom
        from pydicom.uid import CTImageStorage
    except ImportError as exc:
        raise RuntimeError("Install the 'imaging' extra for DICOM support") from exc
    slices, series, frames = [], set(), set()
    for path in paths:
        ds = pydicom.dcmread(str(path))
        if (getattr(ds, "SOPClassUID", None) != CTImageStorage
                or getattr(ds, "Modality", None) != "CT"
                or int(getattr(ds, "NumberOfFrames", 1)) != 1
                or getattr(ds, "RescaleType", None) != "HU"
                or "ModalityLUTSequence" in ds):
            raise ValueError("only conventional single-frame CT with explicit HU supported")
        if ds.file_meta.TransferSyntaxUID.is_compressed:
            raise ValueError("compressed CT transfer syntax not supported")
        series.add(str(ds.SeriesInstanceUID))
        frames.add(str(ds.FrameOfReferenceUID))
        slices.append(CTSlice(
            ds.pixel_array, tuple(ds.ImageOrientationPatient), tuple(ds.ImagePositionPatient),
            tuple(ds.PixelSpacing), float(ds.RescaleSlope), float(ds.RescaleIntercept),
        ))
    if len(series) != 1 or len(frames) != 1:
        raise ValueError("mixed CT series or frames")
    return stack_ct(slices)
