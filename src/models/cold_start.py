"""F3: Content-based cold-start projector into the wALS latent item factor space."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def _build_text_doc(item: dict[str, Any]) -> str:
    return " ".join(
        [
            str(item.get("title", "")),
            str(item.get("subject_name", "")),
            str(item.get("keywords", "")),
            str(item.get("description", "")),
        ]
    ).strip()


def _mean_cosine_similarity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    num = np.sum(y_true * y_pred, axis=1)
    denom = np.linalg.norm(y_true, axis=1) * np.linalg.norm(y_pred, axis=1)
    valid = denom > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / denom[valid]))


@dataclass
class ColdStartProjector:
    """Maps new books (zero loans) via TF-IDF + one-hot subject -> Ridge regression."""

    tfidf: TfidfVectorizer
    subject_encoder: OneHotEncoder
    regressor: Ridge
    target_mean_norm: float
    alpha: float
    val_cosine_sim: float
    val_rmse: float
    raw_val_cosine_sim: float
    norm_match: bool = True

    def _transform_features(self, items: list[dict[str, Any]]) -> sparse.csr_matrix:
        texts = [_build_text_doc(item) for item in items]
        subj = [[str(item.get("subject_code", ""))] for item in items]
        x_text = self.tfidf.transform(texts)
        x_subj = self.subject_encoder.transform(subj)
        return sparse.hstack([x_text, x_subj], format="csr")

    def project(self, items: list[dict[str, Any]]) -> np.ndarray:
        """Return projected latent vectors of shape (len(items), k)."""
        if not items:
            return np.zeros((0, int(self.regressor.coef_.shape[0])), dtype=np.float64)
        x = self._transform_features(items)
        preds = np.asarray(self.regressor.predict(x), dtype=np.float64)
        if self.norm_match and self.target_mean_norm > 0.0:
            norms = np.linalg.norm(preds, axis=1, keepdims=True)
            scale = np.where(norms > 1e-9, self.target_mean_norm / np.maximum(norms, 1e-9), 1.0)
            preds = preds * scale
        return preds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> ColdStartProjector:
        return joblib.load(path)


def fit_cold_start_projector(
    warm_items: list[dict[str, Any]],
    warm_factors: np.ndarray,
    alpha_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 100.0),
    seed: int = 42,
    norm_match: bool = True,
    norm_quantile: float = 0.10,
) -> ColdStartProjector:
    """Fit TF-IDF + subject one-hot + Ridge projector with pseudo-cold-start validation.

    Uses conservative lower-quantile warm-norm matching (default p10) so centroid-averaged
    Ridge projections receive realistic discovery exposure proportional to catalogue share
    without crowding out proven warm books (see ADR-011).
    """
    if len(warm_items) != warm_factors.shape[0]:
        raise ValueError("warm_items length must match warm_factors row count.")
    if len(warm_items) < 10:
        raise ValueError("Need at least 10 warm books to fit the cold-start projector.")

    texts = [_build_text_doc(it) for it in warm_items]
    subjects = [[str(it.get("subject_code", ""))] for it in warm_items]

    train_idx, val_idx = train_test_split(
        np.arange(len(warm_items)),
        test_size=0.2,
        random_state=seed,
    )

    # Select Ridge alpha strictly on validation split (pseudo-cold-start holdout).
    val_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    val_enc = OneHotEncoder(handle_unknown="ignore")

    x_tr = sparse.hstack(
        [
            val_tfidf.fit_transform([texts[i] for i in train_idx]),
            val_enc.fit_transform([subjects[i] for i in train_idx]),
        ],
        format="csr",
    )
    x_va = sparse.hstack(
        [
            val_tfidf.transform([texts[i] for i in val_idx]),
            val_enc.transform([subjects[i] for i in val_idx]),
        ],
        format="csr",
    )
    y_tr = warm_factors[train_idx]
    y_va = warm_factors[val_idx]

    best_alpha = alpha_grid[0]
    best_cos = -2.0
    best_rmse = float("inf")
    best_raw_cos = -2.0
    target_norm_tr = float(np.quantile(np.linalg.norm(y_tr, axis=1), norm_quantile))

    for alpha in alpha_grid:
        reg = Ridge(alpha=alpha, random_state=seed)
        reg.fit(x_tr, y_tr)
        pred_raw = np.asarray(reg.predict(x_va), dtype=np.float64)
        raw_cos = _mean_cosine_similarity(y_va, pred_raw)
        pred_eval = pred_raw
        if norm_match and target_norm_tr > 0.0:
            norms = np.linalg.norm(pred_raw, axis=1, keepdims=True)
            pred_eval = pred_raw * np.where(norms > 1e-9, target_norm_tr / np.maximum(norms, 1e-9), 1.0)
        cos = _mean_cosine_similarity(y_va, pred_eval)
        rmse = float(np.sqrt(np.mean(np.square(y_va - pred_eval))))
        if cos > best_cos:
            best_cos = cos
            best_raw_cos = raw_cos
            best_rmse = rmse
            best_alpha = alpha

    # Refit final projector on all warm books using the CV-selected alpha.
    final_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    final_enc = OneHotEncoder(handle_unknown="ignore")
    x_all = sparse.hstack(
        [final_tfidf.fit_transform(texts), final_enc.fit_transform(subjects)],
        format="csr",
    )
    final_reg = Ridge(alpha=best_alpha, random_state=seed)
    final_reg.fit(x_all, warm_factors)
    final_target_norm = float(np.quantile(np.linalg.norm(warm_factors, axis=1), norm_quantile))

    return ColdStartProjector(
        tfidf=final_tfidf,
        subject_encoder=final_enc,
        regressor=final_reg,
        target_mean_norm=final_target_norm,
        alpha=float(best_alpha),
        val_cosine_sim=round(best_cos, 6),
        val_rmse=round(best_rmse, 6),
        raw_val_cosine_sim=round(best_raw_cos, 6),
        norm_match=norm_match,
    )
