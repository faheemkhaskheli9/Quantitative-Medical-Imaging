import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qmi.cli import main
from qmi.phantoms import phantom
from qmi.radiomics import discretize_roi, extract_radiomics, icc_2_1, run_radiomics


class RadiomicsTests(unittest.TestCase):
    def test_discretize_and_icc_known_fixtures(self):
        vals = np.linspace(0.0, 1.0, 20)
        q_bw, lv_bw = discretize_roi(vals, mode="fixed_bin_width", bin_width=0.25)
        self.assertGreaterEqual(lv_bw, 2)
        self.assertEqual(q_bw.shape, vals.shape)
        q_bc, lv_bc = discretize_roi(vals, mode="fixed_bin_count", n_bins=8)
        self.assertEqual(lv_bc, 8)
        self.assertEqual(q_bc.max(), 7)

        # Identical repeats across distinct objects -> ICC(2,1) == 1.0
        perfect = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])
        self.assertAlmostEqual(icc_2_1(perfect), 1.0, places=6)

        img, msk, _ = phantom("sphere", (20, 20, 20), (1.0, 1.0, 1.0), "identity", [5.0, 5.0, 5.0], 0.1, 7)
        f_ref = extract_radiomics(img, msk, discretization="fixed_bin_width", bin_width=0.15)
        f_erode = extract_radiomics(img, msk, discretization="fixed_bin_width", bin_width=0.15, erode_voxels=1)
        self.assertEqual(f_ref["status"], "valid")
        self.assertLess(f_erode["roi_voxels"], f_ref["roi_voxels"])

    def test_run_radiomics_and_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rad"
            rows = run_radiomics(out, n_phantoms=5, n_repeats=2)
            # 4 conditions x 8 features = 32 aggregate rows
            self.assertEqual(len(rows), 32)
            ref_mean = next(r for r in rows if r["condition"] == "reference_fbw" and r["feature"] == "mean")
            self.assertGreater(ref_mean["icc_2_1"], 0.9)
            self.assertAlmostEqual(ref_mean["spearman_vs_reference"], 1.0, places=6)
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

            out_cli = Path(tmp) / "rad-cli"
            main(["run", "radiomics", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
