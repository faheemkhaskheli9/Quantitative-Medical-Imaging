import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qmi.cli import main
from qmi.geometry import Volume
from qmi.phantoms import phantom
from qmi.robustness import add_noise, resample_to_spacing
from qmi.uncertainty import volume_interval, voxel_calibration


class RobustnessAndUncertaintyTests(unittest.TestCase):
    def test_resample_to_spacing_and_noise_geometry(self):
        image, mask, _ = phantom("sphere", (24, 24, 24), (1.0, 1.0, 1.0), "identity", (5.5, 5.5, 5.5), 0.1, 3)
        coarse = resample_to_spacing(image, (1.0, 1.0, 2.0), is_mask=False)
        np.testing.assert_allclose(coarse.spacing_mm, [1.0, 1.0, 2.0])
        self.assertEqual(coarse.data.shape, (24, 24, 12))
        coarse_mask = resample_to_spacing(mask, (1.0, 1.0, 2.0), is_mask=True)
        self.assertEqual(coarse_mask.data.dtype, bool)
        with self.assertRaises(ValueError):
            resample_to_spacing(image, (1.0, -1.0, 2.0))

        n1 = add_noise(image, 0.25, seed=9)
        n2 = add_noise(image, 0.25, seed=9)
        np.testing.assert_allclose(n1.data, n2.data)
        self.assertTrue(n1.aligned(image))
        with self.assertRaises(ValueError):
            add_noise(image, -0.1, seed=9)

    def test_voxel_calibration_and_volume_interval(self):
        aff = np.eye(4)
        ref = Volume(np.array([[[0, 1], [0, 1]]], dtype=bool), aff)
        perfect = Volume(np.array([[[0.0, 1.0], [0.0, 1.0]]], dtype=float), aff)
        cal = voxel_calibration(ref, perfect)
        self.assertAlmostEqual(cal["voxel_brier"], 0.0, places=9)
        self.assertAlmostEqual(cal["voxel_ece"], 0.0, places=9)

        overconf = Volume(np.array([[[0.9, 0.9], [0.9, 0.9]]], dtype=float), aff)
        cal_bad = voxel_calibration(ref, overconf)
        self.assertAlmostEqual(cal_bad["voxel_ece"], 0.4, places=9)

        iv = volume_interval([1.0, 2.0, 3.0])
        self.assertAlmostEqual(iv["member_volume_mean_ml"], 2.0)
        self.assertAlmostEqual(iv["member_volume_sd_ml"], 1.0)
        self.assertEqual(iv["range_low_ml"], 1.0)
        self.assertEqual(iv["range_high_ml"], 3.0)
        self.assertGreaterEqual(iv["pi95_low_ml"], 0.0)
        self.assertGreater(iv["pi95_high_ml"], iv["range_high_ml"])

    def test_q03_and_q04_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_q03 = root / "q03"
            main(["run", "q03", "--output", str(out_q03)])
            meta3 = json.loads((out_q03 / "run.json").read_text())
            self.assertEqual(meta3["config"]["experiment"], "q03_spacing_noise_sensitivity")
            self.assertFalse(meta3["clinical_validation"])
            self.assertTrue((out_q03 / "metrics.csv").exists())
            self.assertTrue((out_q03 / "cases.csv").exists())

            out_q04 = root / "q04"
            main(["run", "q04", "--ensemble-size", "3", "--output", str(out_q04)])
            meta4 = json.loads((out_q04 / "run.json").read_text())
            self.assertEqual(meta4["config"]["experiment"], "q04_ensemble_uncertainty")
            self.assertEqual(len(meta4["config"]["ensemble_seeds"]), 3)
            self.assertFalse(meta4["clinical_validation"])
            self.assertTrue((out_q04 / "metrics.csv").exists())
            self.assertTrue((out_q04 / "cases.csv").exists())


if __name__ == "__main__":
    unittest.main()
