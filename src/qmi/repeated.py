"""Fixed-data repeatability study; seed variability is not a population CI."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .reporting import write_csv

DEFAULT_SEEDS = (41, 42, 43)


def summarize(runs, group_keys, metric_keys, comparator=None):
    """Return descriptive statistics over seeds; require matching condition grids."""
    if len(runs) < 2:
        raise ValueError("at least two distinct training seeds required")
    grids = {}
    for seed, rows in runs.items():
        grid = {tuple(row[k] for k in group_keys): row for row in rows}
        if not grid or len(grid) != len(rows):
            raise ValueError("empty or duplicate condition grid")
        if grids and set(grid) != set(next(iter(grids.values()))):
            raise ValueError("condition grid differs across seeds")
        grids[seed] = grid

    def stats(condition, metric, values, contrast):
        valid = np.asarray([x for x in values if x is not None], dtype=float)
        if not np.isfinite(valid).all():
            raise ValueError("nonfinite metric")
        return {
            **dict(zip(group_keys, condition)), "metric": metric, "contrast": contrast,
            "n_seeds": len(runs), "n_valid": len(valid),
            "mean": float(valid.mean()) if len(valid) else None,
            "sample_sd": float(valid.std(ddof=1)) if len(valid) > 1 else None,
            "min": float(valid.min()) if len(valid) else None,
            "max": float(valid.max()) if len(valid) else None,
        }

    output = []
    for condition in next(iter(grids.values())):
        for metric in metric_keys:
            values = [grid[condition][metric] for grid in grids.values()]
            output.append(stats(condition, metric, values, "none"))
            if comparator is not None:
                index, reference = comparator
                if condition[index] == reference:
                    continue
                ref = list(condition)
                ref[index] = reference
                ref = tuple(ref)
                if ref not in next(iter(grids.values())):
                    raise ValueError("missing matched comparator")
                diffs = [
                    None if grid[condition][metric] is None or grid[ref][metric] is None
                    else grid[condition][metric] - grid[ref][metric]
                    for grid in grids.values()
                ]
                output.append(stats(condition, metric, diffs, f"minus_{reference}"))
    return output


def run_repeated(output, runner, *, seeds=DEFAULT_SEEDS, data_seed=41,
                 group_keys, metric_keys, comparator=None,
                 synthetic=True, runner_kwargs=None):
    """Run fixed-data repeatability across seeds; preserve child reports and exact input hashes."""
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two distinct training seeds required")
    if any(not isinstance(s, int) or s < 0 for s in (*seeds, data_seed)):
        raise ValueError("seeds must be nonnegative integers")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runs, manifest_hashes, fixed_hashes = {}, {}, None
    extra = dict(runner_kwargs or {})
    for seed in seeds:
        child = output / f"seed-{seed}"
        runs[seed] = runner(child, seed=seed, data_seed=data_seed, **extra)
        raw = (child / "run.json").read_bytes()
        manifest = json.loads(raw)
        hashes = manifest["input_hashes"]
        if fixed_hashes is None:
            fixed_hashes = hashes
        elif hashes != fixed_hashes:
            raise ValueError("input hashes changed across training seeds")
        manifest_hashes[str(seed)] = hashlib.sha256(raw).hexdigest()
    summary = summarize(runs, group_keys, metric_keys, comparator)
    write_csv(output / "seed_metrics.csv", [
        {"training_seed": seed, **row} for seed, rows in runs.items() for row in rows
    ])
    write_csv(output / "summary.csv", summary)
    limitations = (
        ["Fixed synthetic cases across seeds; SD is not a population CI.",
         "Contrasts are condition-matched within each seed.",
         "No clinical dataset or external validation."]
        if synthetic else
        ["Fixed local cases across training seeds; SD is not a population CI.",
         "Contrasts are condition-matched within each seed.",
         "Local dataset repeatability pilot; patient grouping unverified and not clinical validation."]
    )
    (output / "repeat.json").write_text(json.dumps({
        "status": "completed_synthetic_repeatability_pilot" if synthetic else "completed_local_repeatability_pilot",
        "clinical_validation": False, "training_seeds": seeds, "data_seed": data_seed,
        "input_hashes": fixed_hashes, "child_manifest_sha256": manifest_hashes,
        "group_keys": group_keys, "metric_keys": metric_keys, "comparator": comparator,
        "summary_rows": len(summary),
        "limitations": limitations,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
