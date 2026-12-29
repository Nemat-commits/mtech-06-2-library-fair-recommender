"""T5 & T8: Ranking metrics, Gini math, and trade-off sweep verification."""

from __future__ import annotations

import math

import numpy as np

from src.evaluation.metrics import gini_coefficient, item_coverage, ndcg_at_k, recall_at_k, subject_coverage
from src.evaluation.tradeoff import run_tradeoff_sweep
from src.models.als_trainer import train_wals


def test_metrics_math_exactness() -> None:
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=3) == pytest_approx(0.5)
    assert ndcg_at_k(["x", "b"], {"b"}, k=2) == pytest_approx(1.0 / math.log2(3))
    assert gini_coefficient([10.0, 10.0, 10.0, 10.0]) == pytest_approx(0.0)
    # 1 subject gets everything out of 4 -> Gini = 1 - 1/4 = 0.75
    assert gini_coefficient([100.0, 0.0, 0.0, 0.0]) == pytest_approx(0.75)
    assert subject_coverage({"CS": 1.0, "BOT": 0.0}, ["CS", "BOT"]) == pytest_approx(0.5)
    assert item_coverage([["a", "b"], ["b", "c"]], 6) == pytest_approx(0.5)


def pytest_approx(val: float, tol: float = 1e-6):
    import pytest

    return pytest.approx(val, abs=tol)


def test_tradeoff_sweep_produces_baseline_and_marks_infeasible(tmp_path) -> None:
    rng = np.random.default_rng(12)
    subjects = [f"S{i:02d}" for i in range(12)]
    all_books = [f"B{i:03d}" for i in range(48)]
    item_subj = {b: subjects[i % 12] for i, b in enumerate(all_books)}
    users = [f"U{i:02d}" for i in range(40)]
    rows, cols, counts = [], [], []
    seen_train: dict[str, set[str]] = {u: set() for u in users}
    test_rel: dict[str, set[str]] = {}

    for ui, u in enumerate(users):
        # Skew borrowing toward S00 and S01
        chosen = sorted(set(rng.choice(48, size=6, replace=False).tolist()))
        for ci in chosen[:4]:
            rows.append(ui)
            cols.append(ci)
            counts.append(float(rng.integers(1, 4)))
            seen_train[u].add(all_books[ci])
        test_rel[u] = {all_books[ci] for ci in chosen[4:]}

    wals = train_wals(
        users,
        all_books,
        np.array(rows),
        np.array(cols),
        np.array(counts, dtype=np.float32),
        factors=8,
        iterations=10,
        seed=42,
    )
    res = run_tradeoff_sweep(
        wals_model=wals,
        all_book_ids=all_books,
        all_item_vectors=wals.item_factors,
        item_subject_map=item_subj,
        cold_start_book_ids=set(),
        all_subjects=subjects,
        loan_shares_by_subject={s: 1.0 / 12.0 for s in subjects},
        user_seen_train_ids=seen_train,
        user_test_relevant=test_rel,
        min_share_grid=[0.0, 0.05, 0.12],
        top_k=10,
        eval_users_limit=40,
        artifacts_dir=tmp_path,
        top_overall_pool=24,
        min_per_subject_pool=2,
    )
    assert "recall_at_10" in res["popularity_baseline"]
    by_label = {p["min_subject_share"]: p for p in res["points"]}
    assert by_label[0.0]["feasible"] is True
    assert by_label[0.05]["feasible"] is True
    assert by_label[0.05]["min_observed_share"] >= 0.05 - 1e-6
    assert by_label[0.12]["feasible"] is False
    assert (tmp_path / "tradeoff_curve.png").exists()
    assert (tmp_path / "tradeoff_results.csv").exists()
    assert (tmp_path / "tradeoff_results.json").exists()
