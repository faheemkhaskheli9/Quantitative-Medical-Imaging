import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qmi.cli import main
from qmi.harmonization import ComBatHarmonizer, run_q08


class HarmonizationTests(unittest.TestCase):
    def test_combat_reduces_synthetic_batch_location_scale_shift(self):
        rng = np.random.default_rng(11)
        x_a = rng.normal(0.0, 1.0, size=(40, 6))
        x_b = rng.normal(3.5, 2.0, size=(40, 6))
        x = np.vstack([x_a, x_b])
        batches = tuple(["a"] * 40 + ["b"] * 40)
        cb = ComBatHarmonizer.fit(x, batches)
        xh = cb.transform(x, batches)
        raw_gap = float(np.linalg.norm(x_a.mean(axis=0) - x_b.mean(axis=0)))
        harm_gap = float(np.linalg.norm(xh[:40].mean(axis=0) - xh[40:].mean(axis=0)))
        self.assertLess(harm_gap, raw_gap * 0.25)

    def test_run_q08_reduces_scanner_batch_effect_and_preserves_biology(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "q08"
            rows = run_q08(out, seed=23, per_scanner_train=12, per_scanner_test=10)
            self.assertEqual(len(rows), 4)
            by_method = {r["method"]: r for r in rows}

            # Unharmonized features should strongly reveal scanner identity
            self.assertGreater(by_method["unharmonized"]["scanner_auroc"], 0.85)
            # Train-only ComBat should substantially reduce scanner discriminability and centroid shift
            self.assertLess(
                by_method["train_only_combat"]["scanner_auroc"],
                by_method["unharmonized"]["scanner_auroc"],
            )
            self.assertLess(
                by_method["train_only_combat"]["mean_cross_scanner_shift"],
                by_method["unharmonized"]["mean_cross_scanner_shift"],
            )
            # Biological signal and within-scanner ordering should remain strong
            self.assertGreater(by_method["train_only_combat"]["biology_auroc"], 0.75)
            self.assertGreater(by_method["train_only_combat"]["within_scanner_rank_corr"], 0.90)
            # Leakage control must be explicitly tagged
            self.assertFalse(by_method["train_only_combat"]["leakage_control"])
            self.assertTrue(by_method["leaky_full_cohort_combat"]["leakage_control"])

            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])
            self.assertEqual(meta["config"]["benchmark"], "q08_multisite_harmonization")
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "cases.csv").exists())

    def test_cli_q08_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "q08-cli"
            main(["run", "q08", "--output", str(out)])
            self.assertTrue((out / "run.json").exists())
            self.assertTrue((out / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
