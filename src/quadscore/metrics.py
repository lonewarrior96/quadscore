"""Matching and scores.

Counts are summed over pages first and turned into scores once (micro-average), so a page with
many words weighs more than a page with few.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np

from quadscore.geometry import iou_matrix
from quadscore.types import Word


def greedy_match(
    gts: Sequence[Word], preds: Sequence[Word], iou_threshold: float
) -> list[tuple[int, int]]:
    """One-to-one matching: take pairs by descending IoU while both sides are free.

    A pair qualifies when IoU >= ``iou_threshold`` and IoU > 0. Ties break on the lower ground
    truth index, then the lower prediction index, so the result is deterministic.
    """
    m = iou_matrix([g.polygon for g in gts], [p.polygon for p in preds])
    rows, cols = np.nonzero((m > 0) & (m >= iou_threshold))
    order = np.lexsort((cols, rows, -m[rows, cols]))  # last key sorts first
    used_g: set[int] = set()
    used_p: set[int] = set()
    out: list[tuple[int, int]] = []
    for k in order:
        i, j = int(rows[k]), int(cols[k])
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute; each costs 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def kendall_counts(matches: Sequence[tuple[int, int]], groups: Sequence[int]) -> tuple[int, int]:
    """Concordant and discordant pairs of matched words, compared only within a GT group.

    Ground-truth order is the index order of the ground-truth words; engine order is the index
    order of the predictions. Kendall's tau = (C - D) / (C + D).
    """
    by_group: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for gi, pj in matches:
        by_group[groups[gi]].append((gi, pj))
    concordant = discordant = 0
    for pairs in by_group.values():
        pairs.sort()
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                if pairs[a][1] < pairs[b][1]:
                    concordant += 1
                else:
                    discordant += 1
    return concordant, discordant


@dataclass(frozen=True)
class Counts:
    n_gt: int = 0
    n_pred: int = 0
    n_match: int = 0
    n_text_exact: int = 0
    edit_distance: int = 0
    gt_chars: int = 0
    concordant: int = 0
    discordant: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> Counts:
        return cls(**{f.name: int(d[f.name]) for f in fields(cls)})


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _f1(p: float | None, r: float | None) -> float | None:
    """Harmonic mean; 0 if either side is 0 (even if the other is undefined)."""
    if p == 0 or r == 0:
        return 0.0
    if p is None or r is None:
        return None
    return 2 * p * r / (p + r)


@dataclass(frozen=True)
class Scores:
    """Scores derived from :class:`Counts`.

    A ratio with a zero denominator is ``None`` (shown as n/a), never a perfect score: precision
    is undefined when nothing was predicted, recall when there is no ground truth. F1 is 0 when
    either side is 0.
    """

    precision: float | None
    recall: float | None
    f1: float | None
    word_accuracy: float | None  # matched and text exactly equal, over ground-truth words
    e2e_precision: float | None  # matched and text exactly equal, over predicted words
    e2e_f1: float | None
    cer: float | None  # character error rate over matched pairs only (misses are not counted)
    kendall_tau: float | None

    @classmethod
    def from_counts(cls, c: Counts) -> Scores:
        p, r = _ratio(c.n_match, c.n_pred), _ratio(c.n_match, c.n_gt)
        wa, ep = _ratio(c.n_text_exact, c.n_gt), _ratio(c.n_text_exact, c.n_pred)
        pairs = c.concordant + c.discordant
        return cls(
            precision=p,
            recall=r,
            f1=_f1(p, r),
            word_accuracy=wa,
            e2e_precision=ep,
            e2e_f1=_f1(ep, wa),
            cer=_ratio(c.edit_distance, c.gt_chars),
            kendall_tau=_ratio(c.concordant - c.discordant, pairs),
        )


def evaluate_page(gts: Sequence[Word], preds: Sequence[Word], iou_threshold: float) -> Counts:
    matches = greedy_match(gts, preds, iou_threshold)
    exact = edits = chars = 0
    for gi, pj in matches:
        g, p = gts[gi].text, preds[pj].text
        exact += g == p
        edits += levenshtein(g, p)
        chars += len(g)
    c, d = kendall_counts(matches, [g.group for g in gts])
    return Counts(
        n_gt=len(gts),
        n_pred=len(preds),
        n_match=len(matches),
        n_text_exact=exact,
        edit_distance=edits,
        gt_chars=chars,
        concordant=c,
        discordant=d,
    )
