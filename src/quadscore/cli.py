"""Command line: ``quadscore engines | download | run | compare``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from quadscore import __version__
from quadscore.datasets import DATASETS, load_dataset
from quadscore.datasets.funsd import ensure_funsd
from quadscore.engines import ENGINES, EngineUnavailable, get_engine
from quadscore.report import load_run, markdown, summary_rows
from quadscore.runner import run_engine
from quadscore.transforms import Perturbation


def _floats(text: str) -> list[float]:
    try:
        values = [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from e
    if not values or any(not 0 < v <= 1 for v in values):
        raise argparse.ArgumentTypeError("IoU thresholds must be in (0, 1]")
    return values


def _perturbation(text: str) -> Perturbation:
    try:
        return Perturbation.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quadscore", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("engines", help="list engines and whether they are installed")

    dl = sub.add_parser("download", help="fetch a dataset into the cache")
    dl.add_argument("dataset", choices=["funsd"])

    run = sub.add_parser("run", help="evaluate one engine on one dataset")
    run.add_argument("--engine", required=True, choices=sorted(ENGINES))
    run.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    run.add_argument("--split", default="test")
    run.add_argument("--limit", type=int, default=None, help="first N pages (sorted by id)")
    run.add_argument("--iou", type=_floats, default=[0.5, 0.75], help="e.g. 0.5,0.75")
    run.add_argument(
        "--perturb",
        type=_perturbation,
        nargs="*",
        default=[],
        help="extra page variants, e.g. rotate+3 rotate-3 shear+3",
    )
    run.add_argument(
        "--out", type=Path, default=None, help="default: results/<engine>-<dataset>-<split>.json"
    )
    run.add_argument("--quiet", action="store_true")

    cmp_ = sub.add_parser("compare", help="table from one or more run files")
    cmp_.add_argument("runs", type=Path, nargs="+")
    cmp_.add_argument("--iou", type=float, default=0.5)
    cmp_.add_argument("--format", choices=["md", "json"], default="md")
    cmp_.add_argument("--out", type=Path, default=None)
    return parser


def _engines() -> int:
    for name, spec in sorted(ENGINES.items()):
        hint = spec.missing()
        print(f"{name:12} {'missing: ' + hint if hint else 'installed':40} {spec.description}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    try:
        engine = get_engine(args.engine)
    except EngineUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    pages = load_dataset(args.dataset, split=args.split, limit=args.limit)
    log = None if args.quiet else (lambda msg: print(msg, file=sys.stderr))
    try:
        result = run_engine(
            engine,
            pages,
            dataset=args.dataset,
            split=args.split,
            thresholds=args.iou,
            perturbations=args.perturb,
            progress=log,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    stem = f"{args.engine}-{args.dataset}-{args.split}" + (f"-n{args.limit}" if args.limit else "")
    out: Path = args.out or Path("results") / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(markdown(summary_rows([result], iou=args.iou[0])))
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _compare(args: argparse.Namespace) -> int:
    rows = summary_rows([load_run(p) for p in args.runs], iou=args.iou)
    text = markdown(rows) if args.format == "md" else json.dumps(rows, indent=1) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "engines":
        return _engines()
    if args.command == "download":
        print(ensure_funsd())
        return 0
    if args.command == "run":
        return _run(args)
    return _compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
