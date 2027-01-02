import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run
from .harmonization import run_q08
from .pet import run_q05
from .q07_reconstruction import run_q07
from .radiomics import run_radiomics
from .reconstruction import run_q06
from .repeated import run_repeated
from .robustness import run_q03
from .segment_experiment import run_segment
from .uncertainty import run_q04
from .viewer import render_viewer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantitative imaging synthetic pilot")
    parser.add_argument("command", choices=["run", "view"])
    parser.add_argument("experiment", nargs="?", choices=["q01", "segment", "repeat", "q03", "q04", "q05", "q06", "q07", "q08", "radiomics"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/q01-toy"))
    parser.add_argument("--runs", nargs="+", type=Path, help="Completed run directories for view")
    parser.add_argument("--manifest", type=Path, help="Authorized local NIfTI manifest for segment/repeat/q03/q04")
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--backend", choices=["classical", "unet", "auto"], default="classical")
    parser.add_argument("--allow-fallback", action="store_true",
                        help="Fall back to classical context models if --backend unet is requested without PyTorch")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-seed", type=int)
    args = parser.parse_args(argv)
    if args.command == "view":
        if args.experiment is not None or not args.runs:
            parser.error("view requires --runs <dir...> and does not take an experiment name")
        render_viewer(args.runs, args.output)
        print(f"Research viewer HTML: {args.output}")
        return
    if args.runs:
        parser.error("--runs is only for view")
    if args.experiment is None:
        parser.error("run requires an experiment (q01, segment, repeat, q03, q04, q05, q06, q07, q08, radiomics)")
    if args.experiment not in {"segment", "repeat"} and (args.backend != "classical" or args.allow_fallback):
        parser.error("--backend and --allow-fallback are only for segment/repeat")
    if args.experiment == "q08":
        if args.config or args.manifest or args.seeds is not None or args.data_seed is not None:
            parser.error("q08 only accepts --output")
        run_q08(args.output)
        print(f"Q08 multi-scanner harmonization artifacts: {args.output}")
        return
    if args.experiment == "q07":
        if args.config or args.manifest or args.seeds is not None or args.data_seed is not None:
            parser.error("q07 only accepts --output")
        run_q07(args.output)
        print(f"Q07 learned vs DC MRI artifacts: {args.output}")
        return
    if args.experiment == "radiomics":
        if args.config or args.manifest or args.seeds is not None or args.data_seed is not None:
            parser.error("radiomics only accepts --output")
        run_radiomics(args.output)
        print(f"Radiomics repeatability artifacts: {args.output}")
        return
    if args.experiment == "q05":
        if args.config or args.manifest or args.seeds is not None or args.data_seed is not None:
            parser.error("q05 only accepts --output")
        run_q05(args.output)
        print(f"Q05 PET partial-volume artifacts: {args.output}")
        return
    if args.experiment == "q06":
        if args.config or args.manifest or args.seeds is not None or args.data_seed is not None:
            parser.error("q06 only accepts --output")
        run_q06(args.output)
        print(f"Q06 MRI reconstruction artifacts: {args.output}")
        return
    if args.experiment == "q03":
        if args.config or args.seeds is not None:
            parser.error("q03 does not accept --config or --seeds")
        run_q03(args.output, args.manifest, data_seed=args.data_seed)
        print(f"Q03 robustness artifacts: {args.output}")
        return
    if args.experiment == "q04":
        if args.config or args.seeds is not None:
            parser.error("q04 does not accept --config or --seeds")
        run_q04(args.output, args.manifest, data_seed=args.data_seed, ensemble_size=args.ensemble_size)
        print(f"Q04 uncertainty artifacts: {args.output}")
        return
    if args.experiment == "repeat":
        if args.config:
            parser.error("repeat does not accept a q01 config")
        extra = {}
        if args.manifest:
            extra["manifest_path"] = args.manifest
        if args.backend != "classical":
            extra["backend"] = args.backend
        if args.allow_fallback:
            extra["fallback_to_classical"] = True
        run_repeated(
            args.output, run_segment, seeds=args.seeds or (17, 18, 19),
            data_seed=17 if args.data_seed is None else args.data_seed,
            group_keys=('mode',),
            metric_keys=('mean_dice', 'mean_absolute_error_ml', 'mean_signed_error_ml'),
            comparator=(0, '2d'),
            synthetic=not bool(args.manifest), runner_kwargs=extra or None,
        )
        print(f"Repeatability artifacts: {args.output}")
        return
    if args.seeds is not None or args.data_seed is not None:
        parser.error("seed overrides are only for repeat/q03/q04")

    if args.experiment == "segment":
        if args.config:
            parser.error("segment does not accept a q01 config")
        run_segment(
            args.output,
            args.manifest,
            backend=args.backend,
            fallback_to_classical=args.allow_fallback,
        )
        print(f"Segmentation artifacts: {args.output}")
        return
    if args.manifest:
        parser.error("manifest is only for segment/repeat/q03/q04")
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"Q01 synthetic artifacts: {args.output}")
