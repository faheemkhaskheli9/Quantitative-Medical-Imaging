import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from qmi.cli import main
from qmi.phantoms import phantom
from qmi.segment_experiment import run_segment
from qmi.unet import (
    extract_3d_patches,
    fit_unet,
    normalize_volume,
    predict_unet,
    reconstruct_2d_slices,
    reconstruct_3d_from_patches,
    torch_available,
)


class UNetTests(unittest.TestCase):
    def test_normalize_volume_handles_constant_and_standard_data(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        norm, mean, std = normalize_volume(arr)
        self.assertAlmostEqual(float(np.mean(norm)), 0.0, places=5)
        self.assertAlmostEqual(float(np.std(norm)), 1.0, places=5)
        # Apply train-fitted stats to a shifted array.
        shifted, _, _ = normalize_volume(arr + 2.0, mean=mean, std=std)
        self.assertGreater(float(np.mean(shifted)), 1.0)
        # Constant array should not divide by zero.
        const = np.full((4, 4, 4), 5.0, dtype=np.float32)
        const_norm, _, const_std = normalize_volume(const)
        self.assertEqual(const_std, 1.0)
        self.assertTrue(np.allclose(const_norm, 0.0))

    def test_3d_patch_extract_and_reconstruct_exact_roundtrip(self):
        rng = np.random.default_rng(7)
        for shape in [(16, 16, 16), (24, 21, 19), (10, 12, 8)]:
            vol = rng.normal(size=shape).astype(np.float32)
            slices, patches = extract_3d_patches(vol, patch_size=(16, 16, 16), stride=(8, 8, 8))
            self.assertTrue(all(p.shape == (16, 16, 16) for p in patches))
            rebuilt = reconstruct_3d_from_patches(shape, slices, patches)
            self.assertEqual(rebuilt.shape, shape)
            self.assertTrue(np.allclose(rebuilt, vol, atol=1e-5))

    def test_2d_slice_reconstruction_roundtrip(self):
        vol = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        slices = [vol[:, :, z] for z in range(vol.shape[2])]
        rebuilt = reconstruct_2d_slices(slices)
        self.assertEqual(rebuilt.shape, vol.shape)
        self.assertTrue(np.array_equal(rebuilt, vol))

    def test_unet_backend_missing_torch_raises_or_falls_back_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qmi.segment_experiment.torch_available", return_value=False), patch(
                "qmi.unet.torch_available", return_value=False
            ):
                # Strict unet request without fallback must raise ImportError.
                with self.assertRaises(ImportError) as ctx:
                    run_segment(Path(tmp) / "strict-unet", backend="unet")
                self.assertIn("[torch]", str(ctx.exception))

                # Explicit fallback records requested vs. effective backend and limitation.
                out_fb = Path(tmp) / "fallback-unet"
                rows = run_segment(out_fb, backend="unet", fallback_to_classical=True)
                self.assertEqual(len(rows), 2)
                manifest = json.loads((out_fb / "run.json").read_text())
                self.assertEqual(manifest["config"]["requested_backend"], "unet")
                self.assertEqual(manifest["config"]["effective_backend"], "classical")
                self.assertTrue(any("PyTorch not installed" in item for item in manifest["limitations"]))

                # CLI --backend auto falls back cleanly when torch is absent.
                out_auto = Path(tmp) / "auto-cli"
                main(["run", "segment", "--backend", "auto", "--output", str(out_auto)])
                auto_manifest = json.loads((out_auto / "run.json").read_text())
                self.assertEqual(auto_manifest["config"]["requested_backend"], "auto")
                self.assertEqual(auto_manifest["config"]["effective_backend"], "classical")

    @unittest.skipUnless(torch_available(), "PyTorch not installed")
    def test_torch_unet_2d_and_3d_fit_predict_preserves_geometry(self):
        pairs = []
        for i in range(3):
            img, msk, _ = phantom("sphere", (16, 16, 16), (1.0, 1.0, 2.0), "identity", [4.5, 4.5, 4.5], 0.2, 10 + i)
            pairs.append((img, msk))
        for mode in ("2d", "3d"):
            trained = fit_unet(pairs[:2], mode=mode, seed=17, epochs=2, base_channels=4, patch_size=(8, 8, 8), stride=(8, 8, 8))
            self.assertGreater(trained.param_count, 0)
            pred = predict_unet(trained, pairs[2][0])
            self.assertTrue(pred.aligned(pairs[2][0]))
            self.assertEqual(pred.data.shape, pairs[2][0].data.shape)


if __name__ == "__main__":
    unittest.main()
