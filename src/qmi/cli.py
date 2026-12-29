import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantitative imaging synthetic pilot")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("experiment", choices=["q01"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/q01-toy"))
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"Q01 synthetic artifacts: {args.output}")
