"""QMI-014: PET/DICOM metadata, unit-safety, and SUVbw precondition auditor.

Enforces strict physical unit and radiopharmaceutical metadata checks before allowing
SUVbw conversion. Unsupported or incomplete metadata is explicitly flagged rather than
silently assumed. Research software only; never for clinical dosimetry or staging.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Volume

SUPPORTED_NATIVE_UNITS = {"BQML", "CNTS", "PROPCPS", "PROPCNT", "MLMINML"}


@dataclass(frozen=True)
class PETMetadataAudit:
    modality: str
    units: str
    decay_correction: str
    reconstruction_method: str
    series_description: str
    suv_supported: bool
    suv_bw_factor: float | None
    unsupported_reasons: tuple[str, ...]
    slice_count: int
    spacing_mm: tuple[float, float, float] | None
    clinical_validation: bool = False


def parse_dicom_time_seconds(value: str | None) -> float | None:
    """Parse a DICOM TM string (HHMMSS[.ffffff]) into seconds since midnight."""
    if value is None:
        return None
    s = str(value).strip()
    if len(s) < 6:
        return None
    try:
        hh = int(s[0:2])
        mm = int(s[2:4])
        ss = float(s[4:])
    except ValueError:
        return None
    if not (0 <= hh < 24 and 0 <= mm < 60 and 0.0 <= ss < 60.0):
        return None
    return hh * 3600.0 + mm * 60.0 + ss


def audit_pet_headers(
    headers: list[dict],
    *,
    spacing_mm: tuple[float, float, float] | None = None,
) -> PETMetadataAudit:
    """Audit PET DICOM header metadata and determine whether SUVbw is physically supported."""
    if not headers:
        raise ValueError("at least one PET DICOM header is required")
    first = headers[0]
    modality = str(first.get("Modality", "")).strip().upper()
    if modality != "PT":
        raise ValueError(f"expected PET Modality 'PT', got {modality!r}")

    units = str(first.get("Units", "")).strip().upper() or "UNKNOWN"
    decay_corr = str(first.get("DecayCorrection", "")).strip().upper() or "UNKNOWN"
    recon = str(first.get("ReconstructionMethod", "")).strip() or "unknown"
    desc = str(first.get("SeriesDescription", "")).strip() or "unknown"

    # Check consistency across slices for critical quantification tags.
    for idx, h in enumerate(headers[1:], start=1):
        if str(h.get("Modality", "")).strip().upper() != "PT":
            raise ValueError(f"slice {idx} has non-PT modality")
        if (str(h.get("Units", "")).strip().upper() or "UNKNOWN") != units:
            raise ValueError(f"slice {idx} has inconsistent Units")

    reasons: list[str] = []
    if units not in SUPPORTED_NATIVE_UNITS:
        reasons.append(f"unrecognized_units:{units}")
    if units != "BQML":
        reasons.append(f"units_not_bqml:{units}")
    if decay_corr != "START":
        reasons.append(f"decay_correction_not_start:{decay_corr}")

    def _pos_float(key: str) -> float | None:
        raw = first.get(key)
        if raw is None:
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return v if np.isfinite(v) and v > 0.0 else None

    dose_bq = _pos_float("RadionuclideTotalDose")
    half_life_s = _pos_float("RadionuclideHalfLife")
    weight_kg = _pos_float("PatientWeight")
    inj_s = parse_dicom_time_seconds(first.get("RadiopharmaceuticalStartTime"))
    scan_s = parse_dicom_time_seconds(first.get("SeriesTime") or first.get("AcquisitionTime"))

    if dose_bq is None:
        reasons.append("missing_or_invalid_radionuclide_total_dose")
    if half_life_s is None:
        reasons.append("missing_or_invalid_radionuclide_half_life")
    if weight_kg is None:
        reasons.append("missing_or_invalid_patient_weight_kg")
    if inj_s is None:
        reasons.append("missing_or_invalid_injection_time")
    if scan_s is None:
        reasons.append("missing_or_invalid_scan_time")

    elapsed_s: float | None = None
    if inj_s is not None and scan_s is not None:
        elapsed_s = scan_s - inj_s
        if elapsed_s < 0.0:
            reasons.append("negative_decay_elapsed_time")

    suv_supported = len(reasons) == 0
    suv_bw_factor: float | None = None
    if suv_supported:
        assert dose_bq is not None and half_life_s is not None and weight_kg is not None and elapsed_s is not None
        decayed_dose_bq = dose_bq * (2.0 ** (-elapsed_s / half_life_s))
        if not np.isfinite(decayed_dose_bq) or decayed_dose_bq <= 0.0:
            suv_supported = False
            reasons.append("nonpositive_decayed_dose")
        else:
            # Standard SUVbw assuming 1 g/mL tissue density: (weight_g) / decayed_dose_bq
            suv_bw_factor = float((weight_kg * 1000.0) / decayed_dose_bq)

    return PETMetadataAudit(
        modality=modality,
        units=units,
        decay_correction=decay_corr,
        reconstruction_method=recon,
        series_description=desc,
        suv_supported=suv_supported,
        suv_bw_factor=suv_bw_factor,
        unsupported_reasons=tuple(reasons),
        slice_count=len(headers),
        spacing_mm=spacing_mm,
    )


def _extract_header_dict(ds) -> dict:
    info = {
        "Modality": getattr(ds, "Modality", ""),
        "Units": getattr(ds, "Units", ""),
        "DecayCorrection": getattr(ds, "DecayCorrection", ""),
        "ReconstructionMethod": getattr(ds, "ReconstructionMethod", ""),
        "SeriesDescription": getattr(ds, "SeriesDescription", ""),
        "PatientWeight": getattr(ds, "PatientWeight", None),
        "SeriesTime": getattr(ds, "SeriesTime", None),
        "AcquisitionTime": getattr(ds, "AcquisitionTime", None),
    }
    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if seq and len(seq) > 0:
        item = seq[0]
        info["RadionuclideTotalDose"] = getattr(item, "RadionuclideTotalDose", None)
        info["RadionuclideHalfLife"] = getattr(item, "RadionuclideHalfLife", None)
        info["RadiopharmaceuticalStartTime"] = getattr(item, "RadiopharmaceuticalStartTime", None)
    return info


def load_pet_series(directory: Path) -> tuple[Volume, PETMetadataAudit]:
    """Load a classic PET DICOM series in native units (LPS->RAS) with strict metadata audit."""
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError(
            "pydicom is required to load PET DICOM series; install with "
            "`pip install 'quantitative-medical-imaging[imaging]'`."
        ) from exc

    files = sorted(p for p in Path(directory).iterdir() if p.is_file())
    if not files:
        raise ValueError(f"no files found in PET DICOM directory: {directory}")

    slices = [pydicom.dcmread(str(p)) for p in files]
    if len(slices) < 2:
        raise ValueError("PET DICOM series requires at least 2 slices")

    orient0 = np.asarray(slices[0].ImageOrientationPatient, dtype=float)
    row_cos, col_cos = orient0[:3], orient0[3:6]
    normal = np.cross(row_cos, col_cos)
    normal = normal / np.linalg.norm(normal)

    def _proj(ds) -> float:
        return float(np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal))

    slices.sort(key=_proj)
    positions = np.asarray([_proj(ds) for ds in slices], dtype=float)
    diffs = np.diff(positions)
    if np.any(diffs <= 0) or not np.allclose(diffs, diffs[0], rtol=1e-2, atol=1e-2):
        raise ValueError("non-uniform or duplicate slice positions in PET DICOM series")
    dz = float(np.mean(diffs))
    dy, dx = [float(v) for v in slices[0].PixelSpacing]

    arr_list = []
    for ds in slices:
        if not np.allclose(np.asarray(ds.ImageOrientationPatient, dtype=float), orient0, atol=1e-3):
            raise ValueError("inconsistent ImageOrientationPatient across PET slices")
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        if not (np.isfinite(slope) and np.isfinite(intercept)):
            raise ValueError("nonfinite rescale parameters in PET slice")
        arr_list.append(ds.pixel_array.astype(np.float64) * slope + intercept)

    # Stack as (rows, cols, slices) and build LPS->RAS affine
    data = np.stack(arr_list, axis=2)
    origin_lps = np.asarray(slices[0].ImagePositionPatient, dtype=float)
    affine_lps = np.eye(4, dtype=float)
    affine_lps[:3, 0] = col_cos * dy
    affine_lps[:3, 1] = row_cos * dx
    affine_lps[:3, 2] = normal * dz
    affine_lps[:3, 3] = origin_lps
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_ras = lps_to_ras @ affine_lps

    vol = Volume(data, affine_ras)
    audit = audit_pet_headers([_extract_header_dict(ds) for ds in slices], spacing_mm=tuple(float(v) for v in vol.spacing_mm))
    return vol, audit
