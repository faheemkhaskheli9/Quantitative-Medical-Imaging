import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run
from .segment_experiment import run_segment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantitative imaging synthetic pilot")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("experiment", choices=["q01", "segment"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/q01-toy"))
    parser.add_argument("--manifest", type=Path, help="Authorized local NIfTI manifest for segment")
    args = parser.parse_args(argv)
    if args.experiment == "segment":
        if args.config:
            parser.error("segment does not accept a q01 config")
        run_segment(args.output, args.manifest)
        print(f"Segmentation artifacts: {args.output}")
        return
    if args.manifest:
        parser.error("manifest is only for segment")
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"Q01 synthetic artifacts: {args.output}")
