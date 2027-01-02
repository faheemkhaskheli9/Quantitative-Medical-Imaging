import json
from pathlib import Path
import tempfile
import unittest

from qmi.cli import main
from qmi.pet import measure_pet_sphere, pet_sphere_phantom, simulate_pet_reconstruction
from qmi.uncertainty import apply_conformal_intervals, fit_conformal_volume_calibrator


class ConformalAndPETTests(unittest.TestCase):
    def test_split_conformal_calibrator_bias_correction_and_quantiles(self):
        # Constant +0.5 mL bias on validation: bias-corrected interval should collapse near 0 width
        val_ref = [1.0, 2.0, 3.0, 4.0, 5.0]
        val_pred = [1.5, 2.5, 3.5, 4.5, 5.5]
        val_sd = [0.05] * 5
        cal = fit_conformal_volume_calibrator(val_ref, val_pred, val_sd, alpha=0.10)
        self.assertAlmostEqual(cal["val_mean_signed_bias_ml"], 0.5, places=9)
        self.assertAlmostEqual(cal["q_abs_ml"], 0.5, places=9)
        self.assertAlmostEqual(cal["q_bc_ml"], 0.0, places=9)
        iv = apply_conformal_intervals(3.5, 0.05, cal)
        self.assertAlmostEqual(iv["conformal_bc_low_ml"], 3.0, places=9)
        self.assertAlmostEqual(iv["conformal_bc_high_ml"], 3.0, places=9)
        self.assertLess(iv["conformal_bc_width_ml"], iv["conformal_abs_width_ml"])

    def test_pet_partial_volume_monotonicity_and_no_reference_policy(self):
        small = pet_sphere_phantom(10.0)
        large = pet_sphere_phantom(37.0)
        sim_small = simulate_pet_reconstruction(small.activity, psf_fwhm_mm=7.5, rel_noise=0.0, seed=1)
        sim_large = simulate_pet_reconstruction(large.activity, psf_fwhm_mm=7.5, rel_noise=0.0, seed=1)
        m_small = measure_pet_sphere(
            sim_small, small.sphere_mask, small.background_mask,
            hot_true_kbq_ml=small.hot_kbq_ml, bg_true_kbq_ml=small.bg_kbq_ml,
        )
        m_large = measure_pet_sphere(
            sim_large, large.sphere_mask, large.background_mask,
            hot_true_kbq_ml=large.hot_kbq_ml, bg_true_kbq_ml=large.bg_kbq_ml,
        )
        # Larger sphere suffers less partial-volume underestimation
        self.assertLess(m_small["rc_mean"], m_large["rc_mean"])
        self.assertLess(m_small["pve_bias_kbq_ml"], 0.0)

        # Without reference activity, recovery coefficients must be None
        no_ref = measure_pet_sphere(sim_small, small.sphere_mask, small.background_mask)
        self.assertIsNone(no_ref["rc_mean"])
        self.assertIsNone(no_ref["rc_max"])
        self.assertIsNone(no_ref["contrast_recovery_pct"])

    def test_q05_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "q05"
            main(["run", "q05", "--output", str(out)])
            meta = json.loads((out / "run.json").read_text())
            self.assertEqual(meta["config"]["experiment"], "q05_pet_partial_volume_recovery")
            self.assertFalse(meta["clinical_validation"])
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "cases.csv").exists())


if __name__ == "__main__":
    unittest.main()
