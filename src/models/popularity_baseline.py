"""Popularity baseline ranker for Recall@K / NDCG@K comparison (Brief Section 9)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PopularityBaseline:
    """Ranks unseen books strictly by aggregate training loan count."""

    item_ids: list[str]
    item_scores: np.ndarray

    @classmethod
    def fit(cls, item_ids: list[str], train_matrix_csr) -> PopularityBaseline:
        totals = np.asarray(train_matrix_csr.sum(axis=0)).ravel().astype(np.float64)
        return cls(item_ids=list(item_ids), item_scores=totals)

    def score_all(self, seen_item_indices: set[int] | None = None) -> np.ndarray:
        scores = self.item_scores.copy()
        if seen_item_indices:
            for idx in seen_item_indices:
                if 0 <= idx < len(scores):
                    scores[idx] = -np.inf
        return scores

    def top_k_indices(self, k: int, seen_item_indices: set[int] | None = None) -> list[int]:
        scores = self.score_all(seen_item_indices)
        k_eff = min(k, len(scores))
        ranked = np.argsort(-scores, kind="mergesort")
        return [int(i) for i in ranked[:k_eff] if np.isfinite(scores[i])]
