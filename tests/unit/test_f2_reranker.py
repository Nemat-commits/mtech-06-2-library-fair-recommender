"""T3 & T4: Exposure-constrained MILP guarantees and strict HTTP/exception infeasibility checks."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.errors import InfeasibleExposureConstraintError
from src.reranker.milp_reranker import CandidateItem, rerank_cohort, rerank_single_slate


def _make_biased_pool(subjects: list[str], per_subject: int = 4) -> list[CandidateItem]:
    items: list[CandidateItem] = []
    for s_idx, subj in enumerate(subjects):
        base = 10.0 if s_idx == 0 else (5.0 if s_idx == 1 else 0.2)
        for j in range(per_subject):
            items.append(
                CandidateItem(
                    book_id=f"BK-{subj}-{j}",
                    subject_code=subj,
                    raw_score=base - 0.05 * j,
                )
            )
    return items


def test_per_slate_milp_guarantees_minimum_exposure() -> None:
    subjects = ["CS", "BUS", "EE", "URD", "BOT"]
    pool = _make_biased_pool(subjects, per_subject=4)
    min_shares = {s: 0.12 for s in subjects}  # sum = 0.60, 5 subjects <= top_k=10

    res = rerank_single_slate(pool, min_shares=min_shares, top_k=10, mode="per_slate")
    assert res.solver_status == "OPTIMAL"
    assert res.constraint_met is True
    assert len(res.selected) == 10
    assert len({c.book_id for c in res.selected}) == 10

    total_e = sum(res.position_weights)
    for subj, floor in min_shares.items():
        observed = res.subject_exposure[subj] / total_e
        assert observed >= floor - 1e-6, f"Subject {subj} share {observed} < {floor}"


def test_rolling_budget_cohort_guarantees_all_12_subjects_with_k10() -> None:
    subjects = [f"S{i:02d}" for i in range(12)]
    min_shares = {s: 0.06 for s in subjects}  # 12 * 0.06 = 0.72 <= 1.0, |S|=12 > top_k=10
    pools = {f"u{u:03d}": _make_biased_pool(subjects, per_subject=3) for u in range(80)}

    results, shares, avg_ms, all_met = rerank_cohort(
        user_candidate_pools=pools,
        min_shares=min_shares,
        top_k=10,
        mode="rolling_budget",
    )
    assert len(results) == 80
    assert avg_ms >= 0.0
    assert all_met is True
    for subj, floor in min_shares.items():
        assert shares[subj] >= floor - 1e-6, f"Subject {subj} cohort share {shares[subj]} < {floor}"


def test_infeasible_sum_exceeds_one_raises() -> None:
    subjects = [f"S{i:02d}" for i in range(12)]
    pool = _make_biased_pool(subjects)
    min_shares = {s: 0.15 for s in subjects}  # sum = 1.80 > 1.00

    with pytest.raises(InfeasibleExposureConstraintError) as exc_info:
        rerank_single_slate(pool, min_shares=min_shares, top_k=10, mode="rolling_budget")
    assert exc_info.value.status_code == 422
    assert exc_info.value.details["total_required_share"] == 1.8


def test_per_slate_more_subjects_than_k_raises() -> None:
    subjects = [f"S{i:02d}" for i in range(12)]
    pool = _make_biased_pool(subjects)
    min_shares = {s: 0.04 for s in subjects}
    with pytest.raises(InfeasibleExposureConstraintError):
        rerank_single_slate(pool, min_shares=min_shares, top_k=10, mode="per_slate")
