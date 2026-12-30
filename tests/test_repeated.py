import json
from pathlib import Path
import tempfile
import unittest

from qmi.repeated import run_repeated, summarize


class RepeatabilityTest(unittest.TestCase):
    def test_matched_contrast_and_missing(self):
        runs = {
            1: [{"method": "base", "loss": 1.}, {"method": "new", "loss": 3.}],
            2: [{"method": "base", "loss": 2.}, {"method": "new", "loss": 2.}],
            3: [{"method": "base", "loss": 4.}, {"method": "new", "loss": None}],
        }
        rows = summarize(runs, ("method",), ("loss",), (0, "base"))
        delta = next(r for r in rows if r["contrast"] == "minus_base")
        self.assertEqual(delta["n_seeds"], 3)
        self.assertEqual(delta["n_valid"], 2)
        self.assertEqual(delta["mean"], 1.)
        self.assertAlmostEqual(delta["sample_sd"], 2**.5)
        runs[3].pop()
        with self.assertRaises(ValueError):
            summarize(runs, ("method",), ("loss",))

    def test_hash_lock_and_duplicate_seed(self):
        def runner(path, seed, data_seed):
            path.mkdir()
            (path / "run.json").write_text(json.dumps({"input_hashes": {"data": data_seed}}))
            return [{"method": "base", "loss": float(seed)}]

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            kwargs = {"group_keys": ("method",), "metric_keys": ("loss",)}
            with self.assertRaises(ValueError):
                run_repeated(output, runner, seeds=(1, 1), **kwargs)
            self.assertFalse(output.exists())
            rows = run_repeated(output, runner, seeds=(1, 2), **kwargs)
            self.assertEqual(rows[0]["mean"], 1.5)
            self.assertTrue((output / "repeat.json").exists())
            with self.assertRaises(FileExistsError):
                run_repeated(output, runner, seeds=(1, 2), **kwargs)

            def changed(path, seed, data_seed):
                return runner(path, seed, data_seed + seed)

            with self.assertRaisesRegex(ValueError, "input hashes changed"):
                run_repeated(Path(tmp) / "changed", changed, seeds=(1, 2), **kwargs)
