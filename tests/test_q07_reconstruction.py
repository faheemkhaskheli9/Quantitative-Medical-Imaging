import json
from pathlib import Path
import tempfile
import unittest

from qmi.cli import main
from qmi.q07_reconstruction import run_q07


class Q07ReconstructionTests(unittest.TestCase):
    def test_learned_dc_enforces_kspace_consistency_over_learned_no_dc(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "q07"
            rows = run_q07(out, accelerations=(2, 4), n_train=4, n_test=2)
            # 2 accelerations x 4 methods = 8 rows
            self.assertEqual(len(rows), 8)
            by_key = {(r["acceleration"], r["method"]): r for r in rows}
            for acc in (2, 4):
                no_dc = by_key[(acc, "learned_no_dc")]
                with_dc = by_key[(acc, "learned_dc_unrolled")]
                # Hard DC projection must yield near-zero sampled k-space residual
                self.assertLess(with_dc["mean_dc_residual"], 1e-10)
                self.assertGreater(no_dc["mean_dc_residual"], 1e-4)
                self.assertGreaterEqual(with_dc["mean_absent_roi_peak_error"], 0.0)

            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

            out_cli = Path(tmp) / "q07-cli"
            main(["run", "q07", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
