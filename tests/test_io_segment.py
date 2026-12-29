import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qmi.datasets import file_sha256, read_manifest
from qmi.io import CTSlice, load_nifti, stack_ct
from qmi.phantoms import phantom
from qmi.quantification import compare_masks
from qmi.segmentation import fit_context, predict_context


class IOAndSegmentationTests(unittest.TestCase):
    def test_ct_sort_scaling_and_orientation(self):
        def plane(z):
            return CTSlice(np.full((3, 4), z), (1., 0., 0., 0., 1., 0.),
                           (10., 20., z), (2., 3.), 2., -100.)
        v = stack_ct([plane(4), plane(0), plane(2)])
        np.testing.assert_allclose(v.data[0, 0], [-100, -96, -92])
        np.testing.assert_allclose(v.world([1, 2, 1]), [-16, -22, 2])
        self.assertAlmostEqual(v.voxel_volume_mm3, 12.)
        with self.assertRaises(ValueError):
            stack_ct([plane(0), plane(2), plane(5)])
        with self.assertRaises(ValueError):
            stack_ct([plane(0), plane(0)])

    def test_manifest_split_hash_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for i, role in enumerate(["train", "validation", "test"]):
                im, label = root / f"im{i}.nii", root / f"mask{i}.nii"
                im.write_bytes(f"image{i}".encode())
                label.write_bytes(f"mask{i}".encode())
                entries.append({"id": str(i), "group": str(i), "split": role,
                                "image": im.name, "mask": label.name,
                                "image_sha256": file_sha256(im), "mask_sha256": file_sha256(label)})
            m = {"source": "synthetic", "license": "test", "terms_confirmed": True,
                 "cases": entries}
            path = root / "manifest.json"
            path.write_text(json.dumps(m))
            self.assertEqual(len(read_manifest(path)[1]), 3)
            entries[2]["group"] = "0"
            path.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                read_manifest(path)

    def test_context_model_and_geometry(self):
        im, mask, _ = phantom("sphere", (20, 20, 20), (1, 1, 1),
                              "identity", (4, 4, 4), .1, 8)
        for mode in ("2d", "3d"):
            model = fit_context([(im, mask)], mode, max_per_class=100)
            predicted = predict_context(model, im, mode)
            self.assertTrue(im.aligned(predicted))
            self.assertGreater(compare_masks(mask, predicted)["dice"], .9)

    @unittest.skipUnless(importlib.util.find_spec("nibabel"), "nibabel optional extra unavailable")
    def test_nifti_geometry_and_unknown_units(self):
        import nibabel as nib

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.nii.gz"
            a = np.diag([.002, .003, .004, 1.])
            image = nib.Nifti1Image(np.ones((3, 4, 5), np.float32), a)
            image.header.set_xyzt_units("meter")
            nib.save(image, path)
            v = load_nifti(path)
            np.testing.assert_allclose(v.spacing_mm, [2, 3, 4], atol=1e-5)
            image.header.set_xyzt_units("unknown")
            nib.save(image, path)
            with self.assertRaises(ValueError):
                load_nifti(path)

    @unittest.skipUnless(importlib.util.find_spec("pydicom"), "pydicom optional extra unavailable")
    def test_pydicom_read_classic_ct(self):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

        from qmi.io import load_ct_series

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            series, frame = generate_uid(), generate_uid()
            for z in [2, 0]:
                path = Path(tmp) / f"slice{z}.dcm"
                meta = FileMetaDataset()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                meta.MediaStorageSOPClassUID = CTImageStorage
                meta.MediaStorageSOPInstanceUID = generate_uid()
                ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
                ds.SOPClassUID = CTImageStorage
                ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
                ds.SeriesInstanceUID, ds.FrameOfReferenceUID = series, frame
                ds.Modality, ds.RescaleType = "CT", "HU"
                ds.RescaleSlope, ds.RescaleIntercept = 2., -100.
                ds.ImageOrientationPatient = [1., 0., 0., 0., 1., 0.]
                ds.ImagePositionPatient, ds.PixelSpacing = [0., 0., z], [2., 3.]
                ds.Rows, ds.Columns = 3, 4
                ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
                ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
                ds.PixelData = np.full((3, 4), z, dtype="<u2").tobytes()
                ds.save_as(path, enforce_file_format=True)
                paths.append(path)
            vol = load_ct_series(paths)
            np.testing.assert_allclose(vol.data[0, 0], [-100, -96])
            self.assertAlmostEqual(vol.voxel_volume_mm3, 12.)


    @unittest.skipUnless(importlib.util.find_spec("nibabel"), "nibabel optional extra unavailable")
    def test_nifti_manifest_segmentation_smoke(self):
        import nibabel as nib

        from qmi.segment_experiment import run_segment

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for i, role in enumerate(("train", "validation", "test")):
                im, mask, _ = phantom("sphere", (16, 16, 16), (1, 1, 1),
                                      "identity", (3, 3, 3), .1, i)
                paths = [root / f"image{i}.nii.gz", root / f"mask{i}.nii.gz"]
                for vol, path in zip((im, mask), paths):
                    nifti = nib.Nifti1Image(vol.data.astype(np.float32), vol.affine)
                    nifti.header.set_xyzt_units("mm")
                    nib.save(nifti, path)
                entries.append({"id": str(i), "group": str(i), "split": role,
                                "image": paths[0].name, "mask": paths[1].name,
                                "image_sha256": file_sha256(paths[0]),
                                "mask_sha256": file_sha256(paths[1])})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"source": "synthetic NIfTI fixture",
                "license": "synthetic", "terms_confirmed": True, "cases": entries}))
            out = root / "results"
            rows = run_segment(out, manifest)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["n_test"], 1)
            self.assertEqual(json.loads((out / "run.json").read_text())["status"],
                             "completed_local_research_pilot")
