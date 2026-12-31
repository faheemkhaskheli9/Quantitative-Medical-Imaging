import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run
from .repeated import run_repeated
from .segment_experiment import run_segment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantitative imaging synthetic pilot")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("experiment", choices=["q01", "segment", "repeat"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/q01-toy"))
    parser.add_argument("--manifest", type=Path, help="Authorized local NIfTI manifest for segment")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-seed", type=int)
    args = parser.parse_args(argv)
    if args.experiment == "repeat":
        if args.config:
            parser.error("repeat does not accept a q01 config")
        extra = {"manifest_path": args.manifest} if args.manifest else None
        run_repeated(
            args.output, run_segment, seeds=args.seeds or (17, 18, 19),
            data_seed=17 if args.data_seed is None else args.data_seed,
            group_keys=('mode',),
            metric_keys=('mean_dice', 'mean_absolute_error_ml', 'mean_signed_error_ml'),
            comparator=(0, '2d'),
            synthetic=not bool(args.manifest), runner_kwargs=extra,
        )
        print(f"Repeatability artifacts: {args.output}")
        return
    if args.seeds is not None or args.data_seed is not None:
        parser.error("seed overrides are only for repeat")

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
