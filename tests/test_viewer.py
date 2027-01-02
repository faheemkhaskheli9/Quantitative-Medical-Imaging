from pathlib import Path
import tempfile
import unittest

from qmi.cli import main
from qmi.pet import run_q05
from qmi.reconstruction import run_q06
from qmi.viewer import load_run_bundle, render_viewer


class ViewerTests(unittest.TestCase):
    def test_viewer_combines_pet_and_mri_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pet_dir = root / "pet"
            mri_dir = root / "mri"
            run_q05(pet_dir, diameters_mm=(10.0, 22.0), n_repeats=2)
            run_q06(mri_dir, size=32, accelerations=(1, 2), noise_sigmas=(0.0,))
            out_html = root / "viewer.html"
            main(["view", "--runs", str(pet_dir), str(mri_dir), "--output", str(out_html)])
            self.assertTrue(out_html.exists())
            content = out_html.read_text(encoding="utf-8")
            self.assertIn("not a clinical dicom viewer", content.lower())
            self.assertIn("q05_pet_partial_volume_recovery", content)
            self.assertIn("q06_mri_reconstruction_baselines", content)
            self.assertNotIn("<script src=", content)
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)
            with self.assertRaises(FileExistsError):
                render_viewer([pet_dir], out_html)

    def test_viewer_rejects_incomplete_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_run_bundle(Path(tmp))


if __name__ == "__main__":
    unittest.main()
