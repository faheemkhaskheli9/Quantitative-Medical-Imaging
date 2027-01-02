import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qmi.pet_dicom import audit_pet_headers, load_pet_series, parse_dicom_time_seconds


def _has_pydicom() -> bool:
    return importlib.util.find_spec("pydicom") is not None


class PETDicomAuditTests(unittest.TestCase):
    def test_parse_dicom_time_and_suv_preconditions(self):
        self.assertAlmostEqual(parse_dicom_time_seconds("103000"), 10 * 3600 + 30 * 60, places=6)
        self.assertIsNone(parse_dicom_time_seconds("bad"))

        # Complete valid BQML + START decay metadata -> suv_supported=True
        valid_header = {
            "Modality": "PT",
            "Units": "BQML",
            "DecayCorrection": "START",
            "ReconstructionMethod": "OSEM3D+PSF",
            "SeriesDescription": "QIN_PET_PHANTOM_RECON_A",
            "RadionuclideTotalDose": 370e6,  # 370 MBq
            "RadionuclideHalfLife": 6586.2,  # F-18 half-life in seconds
            "PatientWeight": 70.0,
            "RadiopharmaceuticalStartTime": "090000",
            "SeriesTime": "100000",  # 3600 s elapsed
        }
        audit = audit_pet_headers([valid_header, valid_header], spacing_mm=(2.0, 2.0, 3.0))
        self.assertTrue(audit.suv_supported)
        self.assertIsNotNone(audit.suv_bw_factor)
        self.assertGreater(audit.suv_bw_factor, 0.0)
        self.assertEqual(audit.unsupported_reasons, ())
        self.assertFalse(audit.clinical_validation)

        # CNTS units and missing weight -> suv_supported=False with explicit reasons
        bad_header = {**valid_header, "Units": "CNTS", "PatientWeight": None}
        audit_bad = audit_pet_headers([bad_header])
        self.assertFalse(audit_bad.suv_supported)
        self.assertIsNone(audit_bad.suv_bw_factor)
        self.assertIn("units_not_bqml:CNTS", audit_bad.unsupported_reasons)
        self.assertIn("missing_or_invalid_patient_weight_kg", audit_bad.unsupported_reasons)

        # Non-PT modality must raise
        with self.assertRaises(ValueError):
            audit_pet_headers([{**valid_header, "Modality": "CT"}])

    @unittest.skipUnless(_has_pydicom(), "pydicom not installed")
    def test_load_pet_series_pydicom_lps_to_ras_and_audit(self):
        import pydicom
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.sequence import Sequence
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(3):
                meta = FileMetaDataset()
                meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
                meta.MediaStorageSOPInstanceUID = generate_uid()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                ds = FileDataset(str(root / f"slice_{idx:02d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
                ds.is_little_endian = True
                ds.is_implicit_VR = False
                ds.Modality = "PT"
                ds.Units = "BQML"
                ds.DecayCorrection = "START"
                ds.ReconstructionMethod = "OSEM3D"
                ds.SeriesDescription = "SYNTH_PET"
                ds.PatientWeight = 70.0
                ds.SeriesTime = "100000"
                rp = Dataset()
                rp.RadionuclideTotalDose = 370e6
                rp.RadionuclideHalfLife = 6586.2
                rp.RadiopharmaceuticalStartTime = "090000"
                ds.RadiopharmaceuticalInformationSequence = Sequence([rp])
                ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                ds.ImagePositionPatient = [0.0, 0.0, float(idx * 3.0)]
                ds.PixelSpacing = [2.0, 2.0]
                ds.RescaleSlope = 10.0
                ds.RescaleIntercept = 0.0
                ds.Rows = 8
                ds.Columns = 8
                ds.SamplesPerPixel = 1
                ds.PhotometricInterpretation = "MONOCHROME2"
                ds.BitsAllocated = 16
                ds.BitsStored = 16
                ds.HighBit = 15
                ds.PixelRepresentation = 0
                arr = np.full((8, 8), idx + 1, dtype=np.uint16)
                ds.PixelData = arr.tobytes()
                pydicom.dcmwrite(str(root / f"slice_{idx:02d}.dcm"), ds, enforce_file_format=True)

            vol, audit = load_pet_series(root)
            self.assertEqual(vol.data.shape, (8, 8, 3))
            self.assertTrue(np.allclose(vol.spacing_mm, (2.0, 2.0, 3.0)))
            self.assertAlmostEqual(float(vol.data[0, 0, 2]), 30.0, places=5)
            self.assertTrue(audit.suv_supported)
            self.assertEqual(audit.units, "BQML")


if __name__ == "__main__":
    unittest.main()
