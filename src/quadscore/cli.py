"""Command line: quadscore engines | download | run | compare."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from quadscore import __version__
from quadscore.datasets import DATASETS, SPLITS
from quadscore.engines import ENGINES, EngineUnavailable

# numpy, shapely, Pillow and the OCR engines are imported by the commands that use them, so
# `quadscore --help` and `quadscore engines` start fast.
if TYPE_CHECKING:
    from quadscore.engines.base import Engine
    from quadscore.transforms import Perturbation
    from quadscore.types import Page

DESCRIPTION = (
    "Compare OCR and text-detection geometry across engines: every engine's boxes are converted "
    "to one polygon format and scored the same way, on clean and on rotated or sheared pages."
)
EPILOG = """examples:
  quadscore engines
  quadscore run --engine tesseract --dataset synthetic
  quadscore run --engine doctr --dataset funsd --limit 50 --perturb rotate+3 rotate-3 shear+3
  quadscore compare results/*.json"""

SYNTHETIC_NOTE = (
    "note: synthetic ground truth is the font's text box plus 2 px. Engines draw their own box "
    "tightness, so F1 at IoU 0.75 stays well below 1 even on clean pages; that is box "
    "tightness, not misread words."
)


def get_engine(name: str) -> Engine:
    from quadscore.engines import get_engine as _get_engine

    return _get_engine(name)


def load_dataset(name: str, split: str = "test", limit: int | None = None) -> Iterator[Page]:
    from quadscore.datasets import load_dataset as _load_dataset

    return _load_dataset(name, split=split, limit=limit)


def _floats(text: str) -> list[float]:
    try:
        values = [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from e
    if not values or any(not 0 < v <= 1 for v in values):
        raise argparse.ArgumentTypeError("IoU thresholds must be in (0, 1]")
    return values


def _perturbation(text: str) -> Perturbation:
    from quadscore.transforms import Perturbation

    try:
        return Perturbation.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quadscore",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub.add_parser("engines", help="list engines and whether they are installed")

    dl = sub.add_parser("download", help="fetch a dataset into the cache")
    dl.add_argument("dataset", choices=["funsd"], help="dataset to fetch (funsd, ~17 MB)")

    run = sub.add_parser("run", help="evaluate one engine on one dataset")
    run.add_argument(
        "--engine",
        required=True,
        choices=sorted(ENGINES),
        metavar="ENGINE",
        help="one of: %(choices)s (see `quadscore engines` for what is installed)",
    )
    run.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        metavar="DATASET",
        help="one of: %(choices)s (synthetic needs no download)",
    )
    run.add_argument(
        "--split",
        default="test",
        choices=sorted({s for splits in SPLITS.values() for s in splits}),
        help="dataset split: %(choices)s (default: %(default)s; synthetic has only test)",
    )
    run.add_argument("--limit", type=int, default=None, help="first N pages (sorted by id)")
    run.add_argument(
        "--iou",
        type=_floats,
        default=[0.5, 0.75],
        help="comma-separated IoU thresholds (default: 0.5,0.75)",
    )
    run.add_argument(
        "--perturb",
        type=_perturbation,
        nargs="*",
        default=[],
        metavar="VARIANT",
        help="also score rotated or sheared copies of each page: rotate or shear, a sign and "
        "degrees, e.g. rotate+3 rotate-3 shear+3 shear-2",
    )
    run.add_argument(
        "--out", type=Path, default=None, help="default: results/<engine>-<dataset>-<split>.json"
    )
    run.add_argument("--quiet", action="store_true", help="no per-page progress lines")

    cmp_ = sub.add_parser("compare", help="table from one or more run files")
    cmp_.add_argument(
        "runs",
        type=Path,
        nargs="*",
        metavar="RUN",
        help="result files written by `quadscore run` (e.g. results/*.json)",
    )
    cmp_.add_argument("--iou", type=float, default=0.5, help="IoU for the table (default: 0.5)")
    cmp_.add_argument("--format", choices=["md", "json"], default="md", help="default: md")
    cmp_.add_argument("--out", type=Path, default=None, help="write here instead of stdout")
    return parser


def _engines() -> int:
    for name, spec in sorted(ENGINES.items()):
        hint = spec.missing()
        print(f"{name:12} {'missing: ' + hint if hint else 'installed':40} {spec.description}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    from quadscore.report import markdown, summary_rows
    from quadscore.runner import run_engine

    try:
        engine = get_engine(args.engine)
    except EngineUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.split not in SPLITS[args.dataset]:
        print(f"error: {args.dataset} has no split {args.split!r}", file=sys.stderr)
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
    if args.dataset == "synthetic":
        print(SYNTHETIC_NOTE, file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _compare(args: argparse.Namespace) -> int:
    from quadscore.report import load_run, markdown, summary_rows

    missing = [str(p) for p in args.runs if not p.is_file()]
    if not args.runs or missing:
        shown = f" ({', '.join(missing)} not found)" if missing else ""
        print(
            f"error: no result files{shown}; run `quadscore run --engine ... --dataset ...` "
            "first, then `quadscore compare results/*.json`",
            file=sys.stderr,
        )
        return 2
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
        from quadscore.datasets.funsd import ensure_funsd

        print(ensure_funsd())
        return 0
    if args.command == "run":
        return _run(args)
    return _compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
