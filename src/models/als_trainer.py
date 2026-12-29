"""F1: Weighted Alternating Least Squares (wALS) implicit-feedback matrix factorisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy import sparse
from threadpoolctl import threadpool_limits


ConfidenceMode = Literal["linear", "log"]


@dataclass
class WALSTrainedModel:
    """Container holding trained latent matrices and ID mappings."""

    user_ids: list[str]
    item_ids: list[str]
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]
    user_factors: np.ndarray  # shape (|U|, k)
    item_factors: np.ndarray  # shape (|I_warm|, k)
    factors: int
    regularization: float
    alpha: float
    iterations: int
    confidence_mode: ConfidenceMode
    train_matrix_csr: sparse.csr_matrix  # raw repeat counts

    def score_user(self, user_hash: str) -> np.ndarray | None:
        """Return dot-product scores across warm items, or None for cold-start user."""
        idx = self.user_to_idx.get(user_hash)
        if idx is None:
            return None
        return (self.item_factors @ self.user_factors[idx]).astype(np.float64)


def build_confidence_matrix(
    counts_csr: sparse.csr_matrix,
    alpha: float,
    mode: ConfidenceMode = "linear",
) -> sparse.csr_matrix:
    """Apply Hu-Koren-Volinsky confidence scaling c_ui = 1 + alpha * f(r_ui).

    Returns sparse matrix storing the extra weight alpha * f(r_ui) as expected by `implicit`
    (which implicitly adds the baseline confidence of 1.0 to every entry).
    """
    mat = counts_csr.astype(np.float32).tocsr(copy=True)
    if mode == "linear":
        mat.data = (alpha * mat.data).astype(np.float32)
    elif mode == "log":
        mat.data = (alpha * np.log1p(mat.data)).astype(np.float32)
    else:
        raise ValueError(f"Unsupported confidence_mode: {mode}")
    return mat


def train_wals(
    user_ids: list[str],
    item_ids: list[str],
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    factors: int = 32,
    regularization: float = 0.05,
    alpha: float = 20.0,
    iterations: int = 20,
    seed: int = 42,
    confidence_mode: ConfidenceMode = "linear",
) -> WALSTrainedModel:
    """Train implicit wALS on aggregated (user, book, repeat_count) training loans."""
    if len(user_ids) == 0 or len(item_ids) == 0 or len(counts) == 0:
        raise ValueError("Cannot train wALS on empty users, items, or loan interactions.")

    raw_csr = sparse.csr_matrix(
        (counts.astype(np.float32), (rows.astype(np.int32), cols.astype(np.int32))),
        shape=(len(user_ids), len(item_ids)),
    )
    raw_csr.sum_duplicates()

    confidence_extra_csr = build_confidence_matrix(raw_csr, alpha=alpha, mode=confidence_mode)

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=seed,
        use_gpu=False,
        num_threads=1,  # deterministic reproducibility across runs
    )
    # implicit >= 0.7 expects user-item CSR matrix in fit().
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(confidence_extra_csr, show_progress=False)

    user_factors = np.asarray(model.user_factors, dtype=np.float64)
    item_factors = np.asarray(model.item_factors, dtype=np.float64)

    if not np.all(np.isfinite(user_factors)) or not np.all(np.isfinite(item_factors)):
        raise RuntimeError("Trained wALS factors contain NaN or infinite values.")

    return WALSTrainedModel(
        user_ids=list(user_ids),
        item_ids=list(item_ids),
        user_to_idx={u: i for i, u in enumerate(user_ids)},
        item_to_idx={b: i for i, b in enumerate(item_ids)},
        user_factors=user_factors,
        item_factors=item_factors,
        factors=factors,
        regularization=regularization,
        alpha=alpha,
        iterations=iterations,
        confidence_mode=confidence_mode,
        train_matrix_csr=raw_csr,
    )


def numpy_wals_objective(
    counts_csr: sparse.csr_matrix,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    alpha: float,
    regularization: float,
) -> float:
    """Reference Hu-Koren-Volinsky weighted squared-error objective for unit-test sanity checks."""
    r = counts_csr.toarray().astype(np.float64)
    p = (r > 0).astype(np.float64)
    c = 1.0 + alpha * r
    pred = user_factors @ item_factors.T
    data_loss = float(np.sum(c * np.square(p - pred)))
    reg_loss = float(
        regularization * (np.sum(np.square(user_factors)) + np.sum(np.square(item_factors)))
    )
    return data_loss + reg_loss
