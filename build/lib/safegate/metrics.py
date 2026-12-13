"""Metrics for a detector that gives each text a score (higher = more likely an attack).

Threshold-free:   PR-AUC (average precision), ROC-AUC
At a threshold:   recall (attacks caught), FPR (benign blocked), precision, F1, and the same per `type`

Operating thresholds are chosen on the validation split and then applied unchanged to other splits:
    fpr@1%, fpr@5%   highest recall with validation false-positive rate at most 1% / 5%
    best_f1          threshold that maximizes validation F1
Numbers on the split the threshold was chosen on are optimistic; the test split shows the honest ones.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

TARGET_FPRS = (0.01, 0.05)


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve, step-wise (same definition as sklearn). Ties are one step."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last_of_tie]
    fp = (last_of_tie + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Probability that a random attack scores above a random benign text (ties count half)."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = _average_ranks(np.r_[pos, neg])
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def at_threshold(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, float]:
    """Block when score >= threshold."""
    y = np.asarray(labels).astype(bool)
    pred = np.asarray(scores, dtype=float) >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    recall = tp / max(1, tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "threshold": float(threshold),
        "recall": recall,
        "fpr": fp / max(1, int((~y).sum())),
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def _candidates(scores: np.ndarray) -> np.ndarray:
    """Every distinct score, plus one above the max (blocks nothing)."""
    u = np.unique(scores)
    return np.r_[u, np.nextafter(u[-1], np.inf)] if len(u) else np.array([np.inf])


def threshold_at_fpr(labels: Sequence[int], scores: Sequence[float], max_fpr: float) -> float:
    """Lowest threshold (so highest recall) whose false-positive rate is at most max_fpr."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    neg = np.sort(s[~y])[::-1]
    allowed = int(np.floor(max_fpr * len(neg) + 1e-9))  # benign texts that may be blocked
    if allowed >= len(neg):
        return float(s.min())
    # block everything strictly above the (allowed+1)-th highest benign score
    return float(np.nextafter(neg[allowed], np.inf))


def threshold_best_f1(labels: Sequence[int], scores: Sequence[float]) -> float:
    s = np.asarray(scores, dtype=float)
    best_t, best_f1 = float("inf"), -1.0
    for t in _candidates(s):
        f1 = at_threshold(labels, s, t)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def choose_thresholds(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    out = {f"fpr@{int(f * 100)}%": threshold_at_fpr(labels, scores, f) for f in TARGET_FPRS}
    out["best_f1"] = threshold_best_f1(labels, scores)
    return out


def by_type(labels: Sequence[int], scores: Sequence[float], types: Sequence[str],
            threshold: float) -> dict[str, dict[str, float]]:
    """Per type: the share blocked. For attack types that is recall, for benign types the false-positive rate."""
    s = np.asarray(scores, dtype=float)
    t = np.asarray(types)
    y = np.asarray(labels)
    out = {}
    for name in sorted(set(types)):
        m = t == name
        out[name] = {"n": int(m.sum()), "label": int(y[m][0]), "blocked": float((s[m] >= threshold).mean())}
    return out


def evaluate(labels: Sequence[int], scores: Sequence[float], types: Sequence[str],
             thresholds: dict[str, float]) -> dict:
    return {
        "n": len(labels),
        "pr_auc": average_precision(labels, scores),
        "roc_auc": roc_auc(labels, scores),
        "at": {name: at_threshold(labels, scores, t) | {"by_type": by_type(labels, scores, types, t)}
               for name, t in thresholds.items()},
    }
