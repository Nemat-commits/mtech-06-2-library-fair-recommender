"""T1: Implicit wALS training, confidence weighting, and popularity baseline sanity."""

from __future__ import annotations

import numpy as np

from src.models.als_trainer import build_confidence_matrix, numpy_wals_objective, train_wals
from src.models.popularity_baseline import PopularityBaseline


def test_wals_learns_repeat_weighted_factors_and_finite_objective() -> None:
    user_ids = [f"u{i}" for i in range(6)]
    item_ids = [f"b{j}" for j in range(6)]
    # Clear two-cluster preference structure with repeat loans on preferred cluster.
    rows = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5])
    cols = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5, 3, 4, 5])
    counts = np.array([5, 4, 3, 4, 5, 3, 3, 4, 5, 5, 4, 3, 4, 5, 3, 3, 4, 5], dtype=np.float32)

    model = train_wals(
        user_ids=user_ids,
        item_ids=item_ids,
        rows=rows,
        cols=cols,
        counts=counts,
        factors=4,
        regularization=0.05,
        alpha=20.0,
        iterations=25,
        seed=42,
    )
    assert model.user_factors.shape == (6, 4)
    assert model.item_factors.shape == (6, 4)
    assert np.all(np.isfinite(model.user_factors))
    assert np.all(np.isfinite(model.item_factors))

    obj = numpy_wals_objective(model.train_matrix_csr, model.user_factors, model.item_factors, alpha=20.0, regularization=0.05)
    assert np.isfinite(obj) and obj >= 0.0

    # Users in cluster 0 should score cluster-0 items higher than cluster-1 items.
    s0 = model.score_user("u0")
    assert s0 is not None
    assert np.mean(s0[:3]) > np.mean(s0[3:])
    assert model.score_user("unknown-user") is None

    # Log confidence mode scales strictly less aggressively than linear for repeat counts > 1.
    c_lin = build_confidence_matrix(model.train_matrix_csr, alpha=20.0, mode="linear")
    c_log = build_confidence_matrix(model.train_matrix_csr, alpha=20.0, mode="log")
    assert float(c_log.data.max()) < float(c_lin.data.max())


def test_popularity_baseline_excludes_seen() -> None:
    user_ids = ["u0", "u1", "u2"]
    item_ids = ["b0", "b1", "b2", "b3"]
    rows = np.array([0, 1, 2, 0, 1, 2])
    cols = np.array([0, 0, 0, 1, 2, 3])
    counts = np.array([5, 5, 5, 1, 2, 3], dtype=np.float32)
    model = train_wals(user_ids, item_ids, rows, cols, counts, factors=2, iterations=5, seed=1)
    baseline = PopularityBaseline.fit(item_ids, model.train_matrix_csr)
    assert baseline.top_k_indices(2)[0] == 0
    assert 0 not in baseline.top_k_indices(2, seen_item_indices={0})
