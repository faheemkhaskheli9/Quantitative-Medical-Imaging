import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qmi.cli import main
from qmi.reconstruction import (
    acquire_kspace,
    cartesian_mask,
    fft2c,
    ifft2c,
    mri_phantom,
    reconstruction_metrics,
    ssim_2d,
    tv_reconstruct,
    zero_filled_reconstruct,
)


class ReconstructionTests(unittest.TestCase):
    def test_fft2c_roundtrip_and_parseval(self):
        rng = np.random.default_rng(7)
        img = rng.normal(size=(32, 32))
        k = fft2c(img)
        recovered = ifft2c(k)
        np.testing.assert_allclose(recovered, img, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(k)), float(np.linalg.norm(img)), places=11)

    def test_full_sampling_exact_and_data_consistency(self):
        ph = mri_phantom(32, lesion_radius_px=3.0, seed=11)
        full_mask = cartesian_mask((32, 32), 1)
        k_full = acquire_kspace(ph.image, full_mask, noise_sigma=0.0)
        zf = zero_filled_reconstruct(k_full, full_mask)
        m_full = reconstruction_metrics(ph, zf, k_full, full_mask)
        self.assertLess(m_full["nmse"], 1e-24)
        self.assertAlmostEqual(m_full["ssim"], 1.0, places=9)
        self.assertLess(m_full["kspace_dc_rel_error"], 1e-12)

        mask4 = cartesian_mask((32, 32), 4, seed=19)
        k4 = acquire_kspace(ph.image, mask4, noise_sigma=0.0)
        tv_dc = tv_reconstruct(k4, mask4, lam=0.015, steps=20, enforce_dc=True)
        tv_soft = tv_reconstruct(k4, mask4, lam=0.08, steps=20, enforce_dc=False)
        m_dc = reconstruction_metrics(ph, tv_dc, k4, mask4)
        m_soft = reconstruction_metrics(ph, tv_soft, k4, mask4)
        # Hard DC projection enforces exact sampled k-space consistency; soft TV trades DC for smoothing
        self.assertLess(m_dc["kspace_dc_rel_error"], 1e-12)
        self.assertGreater(m_soft["kspace_dc_rel_error"], 1e-4)
        self.assertAlmostEqual(ssim_2d(ph.image, ph.image), 1.0, places=9)

    def test_q06_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "q06"
            main(["run", "q06", "--output", str(out)])
            meta = json.loads((out / "run.json").read_text())
            self.assertEqual(meta["config"]["experiment"], "q06_mri_reconstruction_baselines")
            self.assertFalse(meta["clinical_validation"])
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "cases.csv").exists())


if __name__ == "__main__":
    unittest.main()
