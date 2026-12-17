"""Classification metrics with no dependencies (so they run the same in Colab and locally)."""

import math
from collections.abc import Sequence


def accuracy(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold) if gold else 0.0


def f1_per_label(gold: Sequence[str], pred: Sequence[str | None], labels: Sequence[str]) -> dict[str, float]:
    """F1 per label. An invalid prediction (None) counts as a miss for the gold label."""
    scores: dict[str, float] = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        scores[label] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return scores


def macro_f1(gold: Sequence[str], pred: Sequence[str | None], labels: Sequence[str]) -> float:
    scores = f1_per_label(gold, pred, labels)
    return sum(scores.values()) / len(scores) if scores else 0.0


def confusion(gold: Sequence[str], pred: Sequence[str | None], labels: Sequence[str]) -> dict[str, dict[str, int]]:
    """confusion[gold][pred]; invalid predictions land in the 'invalid' column."""
    cols = [*labels, "invalid"]
    matrix = {g: {p: 0 for p in cols} for g in labels}
    for g, p in zip(gold, pred, strict=True):
        matrix[g][p if p is not None and p in labels else "invalid"] += 1
    return matrix


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]
