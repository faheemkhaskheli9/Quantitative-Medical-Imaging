"""Small, local research artifact writer. No network or patient data."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path


def stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def array_hash(array) -> str:
    """Hash shape, dtype and contiguous values (not only seed/config)."""
    import numpy as np

    a = np.ascontiguousarray(array)
    h = hashlib.sha256(f"{a.dtype}:{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty result table")
    cols = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def write_run(output: Path, config: dict, rows: list[dict], cases: list[dict],
              input_hashes: dict, duration_seconds: float, limitations: list[str], *,
              synthetic: bool = True) -> None:
    """Write a fresh run; refusing overwrite protects previous evidence."""
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "cases.csv", cases)
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    manifest = {
        "status": "completed_synthetic_pilot" if synthetic else "completed_local_research_pilot",
        "clinical_validation": False,
        "config": config,
        "config_sha256": stable_hash(config),
        "input_hashes": input_hashes,
        "git_commit": sha,
        "source_sha256": source.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": versions,
        "duration_seconds": duration_seconds,
        "limitations": limitations,
        "metric_rows": len(rows),
        "case_rows": len(cases),
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
