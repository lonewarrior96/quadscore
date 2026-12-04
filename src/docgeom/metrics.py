"""Matching and scores.

Counts are summed over pages first and turned into scores once (micro-average), so a page with
many words weighs more than a page with few.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np

from docgeom.geometry import iou_matrix
from docgeom.types import Word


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


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


@dataclass(frozen=True)
class Scores:
    """Scores derived from :class:`Counts`.

    Empty-set conventions: precision is 1.0 when nothing was predicted, recall is 1.0 when there
    is no ground truth. CER and Kendall's tau are ``None`` when undefined.
    """

    precision: float
    recall: float
    f1: float
    word_accuracy: float  # matched and text exactly equal, over ground-truth words
    e2e_precision: float  # matched and text exactly equal, over predicted words
    e2e_f1: float
    cer: float | None  # character error rate over matched pairs only
    kendall_tau: float | None

    @classmethod
    def from_counts(cls, c: Counts) -> Scores:
        p = c.n_match / c.n_pred if c.n_pred else 1.0
        r = c.n_match / c.n_gt if c.n_gt else 1.0
        wa = c.n_text_exact / c.n_gt if c.n_gt else 1.0
        ep = c.n_text_exact / c.n_pred if c.n_pred else 1.0
        pairs = c.concordant + c.discordant
        return cls(
            precision=p,
            recall=r,
            f1=_f1(p, r),
            word_accuracy=wa,
            e2e_precision=ep,
            e2e_f1=_f1(ep, wa),
            cer=c.edit_distance / c.gt_chars if c.gt_chars else None,
            kendall_tau=(c.concordant - c.discordant) / pairs if pairs else None,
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
