"""Ranking accuracy, coverage, and Gini exposure fairness metrics (F4)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def recall_at_k(recommended: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant or k <= 0:
        return 0.0
    hits = sum(1 for item_id in recommended[:k] if item_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, item_id in enumerate(recommended[:k], start=1):
        if item_id in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def gini_coefficient(exposures: Sequence[float]) -> float:
    """Compute Gini exposure inequality in [0.0, 1.0) (0.0 = exact equality)."""
    arr = np.asarray(exposures, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0):
        raise ValueError("Exposure values must be non-negative.")
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 0.0
    diff_sum = float(np.sum(np.abs(arr[:, None] - arr[None, :])))
    return diff_sum / (2.0 * arr.size * total)


def subject_coverage(exposures_by_subject: Mapping[str, float], all_subjects: Sequence[str]) -> float:
    if not all_subjects:
        return 0.0
    covered = sum(1 for s in all_subjects if exposures_by_subject.get(s, 0.0) > 1e-12)
    return covered / len(all_subjects)


def item_coverage(recommended_lists: Sequence[Sequence[str]], total_catalogue_size: int) -> float:
    if total_catalogue_size <= 0:
        return 0.0
    unique_items = {item_id for rec in recommended_lists for item_id in rec}
    return len(unique_items) / total_catalogue_size


def min_observed_share(shares_by_subject: Mapping[str, float], all_subjects: Sequence[str]) -> float:
    if not all_subjects:
        return 0.0
    return float(min(shares_by_subject.get(s, 0.0) for s in all_subjects))
