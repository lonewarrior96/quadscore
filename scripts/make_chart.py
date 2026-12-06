"""Draw the README hero chart from the benchmark result files.

F1 at IoU 0.5 per engine on the original FUNSD pages and on the worst of the rotated or sheared
copies of the same pages. Reads docs/results/*-funsd.json, writes docs/assets/robustness.png.

    pip install matplotlib   # not a quadscore dependency
    python scripts/make_chart.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quadscore.report import load_run, summary_rows  # noqa: E402

ORIGINAL = "#257de0"  # blue
WORST = "#f47230"  # orange
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "docs/results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/assets/robustness.png")
    args = parser.parse_args()
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("needs matplotlib: pip install matplotlib", file=sys.stderr)
        return 2

    runs = [load_run(p) for p in sorted(args.results.glob("*-funsd.json"))]
    if not runs:
        print(f"no *-funsd.json files in {args.results}", file=sys.stderr)
        return 2
    rows = []
    for r in summary_rows(runs, iou=0.5):
        perturbed = [v for v in r["perturbed_f1"].values() if v is not None]
        if r["f1"] is None or not perturbed:
            continue
        worst_name = min(r["perturbed_f1"], key=lambda k: r["perturbed_f1"][k] or 2.0)
        rows.append((r["engine"], r["f1"], min(perturbed), worst_name, r["pages"]))
    rows.sort(key=lambda row: row[1])  # best engine on top
    pages = rows[0][4]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.6), dpi=200)
    for y, (_name, orig, worst, worst_name, _n) in enumerate(rows):
        ax.plot([worst, orig], [y, y], color=GRID, linewidth=4, solid_capstyle="round", zorder=1)
        ax.scatter([orig], [y], s=70, color=ORIGINAL, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter([worst], [y], s=70, color=WORST, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(
            f"{orig:.2f}",
            (orig, y),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK,
        )
        ax.annotate(
            f"{worst:.2f} ({worst_name})",
            (worst, y),
            xytext=(-9, 0),
            textcoords="offset points",
            va="center",
            ha="right",
            fontsize=8.5,
            color=MUTED,
        )
    ax.set_yticks(range(len(rows)), [row[0] for row in rows], fontsize=10, color=INK)
    lo = min(row[2] for row in rows)
    ax.set_xlim(max(0.0, lo - 0.25), 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Word detection F1 at IoU 0.5 (higher is better)", fontsize=9, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ORIGINAL, label="original page"),
        plt.Line2D(
            [], [], marker="o", linestyle="", color=WORST, label="worst of rotate ±3° / shear 3°"
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handletextpad=0.2,
    )
    ax.set_title(
        "How much does a 3° tilt cost each OCR engine?",
        loc="left",
        fontsize=12,
        color=INK,
        fontweight="bold",
        pad=34,
    )
    fig.text(
        0.01,
        0.01,
        f"FUNSD test split, {pages} pages, default models, laptop CPU. A small sample: "
        "a smoke test, not a leaderboard. Made with scripts/make_chart.py.",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
