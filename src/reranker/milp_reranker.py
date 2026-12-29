"""F2: Exposure-constrained re-ranking via exact HiGHS MILP (`scipy.optimize.milp`).

Implements two mathematically honest modes:
1. `per_slate`: Exact position-weighted binary assignment MILP enforcing subject exposure
   floors within a single top-K slate (valid when constrained subjects fit in K slots).
2. `rolling_budget`: Exact position-weighted binary assignment MILP driven by cumulative
   exposure deficits from `exposure_log`, prioritizing the most under-exposed subjects
   with hard slot constraints so cumulative cohort exposure converges above target floors.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from src.core.errors import InfeasibleExposureConstraintError
from src.reranker.constraints import position_exposure_weights, validate_exposure_constraints


@dataclass(frozen=True)
class CandidateItem:
    book_id: str
    subject_code: str
    raw_score: float
    is_cold_start: bool = False


@dataclass
class RerankResult:
    selected: list[CandidateItem]
    position_weights: list[float]
    solver_status: str
    solver_ms: float
    mode: str
    constraint_met: bool
    subject_exposure: dict[str, float]


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-12:
        return np.ones_like(scores, dtype=np.float64) * 0.5
    return (scores - s_min) / (s_max - s_min)


def build_candidate_pool(
    all_items: list[CandidateItem],
    top_overall: int = 60,
    min_per_subject: int = 6,
) -> list[CandidateItem]:
    """Select top-M overall items plus top-r items per subject so fairness remains feasible."""
    ordered = sorted(all_items, key=lambda c: (-c.raw_score, c.book_id))
    chosen: dict[str, CandidateItem] = {}
    for item in ordered[:top_overall]:
        chosen[item.book_id] = item
    per_subj_counts: dict[str, int] = {}
    for item in ordered:
        cnt = per_subj_counts.get(item.subject_code, 0)
        if cnt < min_per_subject:
            chosen[item.book_id] = item
            per_subj_counts[item.subject_code] = cnt + 1
    return sorted(chosen.values(), key=lambda c: (-c.raw_score, c.book_id))


def _solve_assignment_milp(
    candidates: list[CandidateItem],
    item_utilities: np.ndarray,
    top_k: int,
    subject_min_exposure: dict[str, float] | None = None,
    subject_min_slots: dict[str, int] | None = None,
) -> tuple[list[int], str, float]:
    """Solve binary assignment x_{i,r} in {0,1} maximizing sum(utility_i * e_r * x_{i,r}).

    Variables are flattened as idx = i * K + r.
    """
    m = len(candidates)
    k = top_k
    if m < k:
        raise InfeasibleExposureConstraintError(
            f"Candidate pool size ({m}) is smaller than requested top_k ({k})."
        )

    weights = position_exposure_weights(k)
    n_vars = m * k

    # Objective: scipy.optimize.milp minimizes c^T x, so negate utility * e_r.
    c = -(item_utilities[:, None] * weights[None, :]).reshape(-1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    row_idx = 0

    # Constraint 1: Each book appears at most once: sum_r x_{i,r} <= 1
    for i in range(m):
        base = i * k
        for r in range(k):
            rows.append(row_idx)
            cols.append(base + r)
            vals.append(1.0)
        lb.append(0.0)
        ub.append(1.0)
        row_idx += 1

    # Constraint 2: Each rank slot holds exactly one book: sum_i x_{i,r} == 1
    for r in range(k):
        for i in range(m):
            rows.append(row_idx)
            cols.append(i * k + r)
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        row_idx += 1

    # Group candidate indices by subject
    by_subject: dict[str, list[int]] = {}
    for i, item in enumerate(candidates):
        by_subject.setdefault(item.subject_code, []).append(i)

    # Constraint 3: Exact DCG position-weighted subject exposure floors
    if subject_min_exposure:
        for subj, min_e in subject_min_exposure.items():
            if min_e <= 0.0:
                continue
            indices = by_subject.get(subj, [])
            if not indices:
                raise InfeasibleExposureConstraintError(
                    f"No candidate items available for constrained subject '{subj}'."
                )
            for i in indices:
                base = i * k
                for r in range(k):
                    rows.append(row_idx)
                    cols.append(base + r)
                    vals.append(float(weights[r]))
            lb.append(float(min_e) - 1e-9)
            ub.append(np.inf)
            row_idx += 1

    # Constraint 4: Hard integer minimum slot counts per subject
    if subject_min_slots:
        for subj, q_min in subject_min_slots.items():
            if q_min <= 0:
                continue
            indices = by_subject.get(subj, [])
            if len(indices) < q_min:
                raise InfeasibleExposureConstraintError(
                    f"Subject '{subj}' needs {q_min} slots but only {len(indices)} candidates exist."
                )
            for i in indices:
                base = i * k
                for r in range(k):
                    rows.append(row_idx)
                    cols.append(base + r)
                    vals.append(1.0)
            lb.append(float(q_min))
            ub.append(np.inf)
            row_idx += 1

    a_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))
    constraints = LinearConstraint(a_mat, lb=np.array(lb), ub=np.array(ub))

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": 5.0, "presolve": True},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success or res.x is None:
        raise InfeasibleExposureConstraintError(
            "MILP solver could not satisfy the requested exposure constraints.",
            details={"solver_status": str(res.status), "solver_message": str(res.message)},
        )

    x = np.rint(res.x).reshape(m, k)
    picked: list[int] = []
    for r in range(k):
        i_sel = int(np.argmax(x[:, r]))
        picked.append(i_sel)
    return picked, "OPTIMAL", round(elapsed_ms, 3)


def rerank_single_slate(
    candidates: list[CandidateItem],
    min_shares: Mapping[str, float],
    top_k: int = 10,
    mode: str = "rolling_budget",
    cumulative_exposure: Mapping[str, float] | None = None,
    deficit_boost: float = 0.65,
    ensure_cold_boost: float = 0.0,
) -> RerankResult:
    """Re-rank one user's candidate pool with exact HiGHS MILP under the chosen fairness mode."""
    subject_counts: dict[str, int] = {}
    for item in candidates:
        subject_counts[item.subject_code] = subject_counts.get(item.subject_code, 0) + 1

    validate_exposure_constraints(
        min_shares=min_shares,
        subject_candidate_counts=subject_counts,
        top_k=top_k,
        mode=mode,
    )

    weights = position_exposure_weights(top_k)
    total_e = float(np.sum(weights))
    raw_scores = np.array([c.raw_score for c in candidates], dtype=np.float64)
    norm_scores = _normalize_scores(raw_scores)

    if ensure_cold_boost > 0.0:
        cold_mask = np.array([1.0 if c.is_cold_start else 0.0 for c in candidates], dtype=np.float64)
        norm_scores = norm_scores + ensure_cold_boost * cold_mask

    if mode == "per_slate":
        req_exposure = {s: share * total_e for s, share in min_shares.items() if share > 0.0}
        picked_indices, status, elapsed_ms = _solve_assignment_milp(
            candidates=candidates,
            item_utilities=norm_scores,
            top_k=top_k,
            subject_min_exposure=req_exposure,
        )
    else:
        # rolling_budget mode: compute cumulative deficits against target floors.
        cum = cumulative_exposure or {}
        total_prev = float(sum(cum.values()))
        target_total = total_prev + total_e
        deficits: dict[str, float] = {}
        for s, share in min_shares.items():
            if share <= 0.0:
                continue
            d = share * target_total - float(cum.get(s, 0.0))
            if d > 1e-9:
                deficits[s] = d

        # Prioritize most under-exposed subjects with exact MILP hard slot constraints.
        # Compute how many slots are needed so each lagging subject catches up quickly while preserving relevance.
        ordered_deficits = sorted(deficits.items(), key=lambda kv: -kv[1])
        hard_slots: dict[str, int] = {}
        slots_used = 0
        min_slot_weight = float(weights[-1])

        for subj, deficit in ordered_deficits:
            if slots_used >= top_k:
                break
            needed = max(1, min(math.ceil(deficit / max(min_slot_weight, 1e-9)), 2))
            avail = subject_counts.get(subj, 0)
            grant = min(needed, avail, top_k - slots_used)
            if grant > 0:
                hard_slots[subj] = grant
                slots_used += grant

        # Gentle deficit-proportional utility boost so highest-deficit subjects win higher DCG ranks.
        max_def = max(deficits.values()) if deficits else 0.0
        utilities = norm_scores.copy()
        if max_def > 0.0:
            for i, item in enumerate(candidates):
                if item.subject_code in deficits:
                    utilities[i] += deficit_boost * (deficits[item.subject_code] / max_def)

        picked_indices, status, elapsed_ms = _solve_assignment_milp(
            candidates=candidates,
            item_utilities=utilities,
            top_k=top_k,
            subject_min_slots=hard_slots if hard_slots else None,
        )

    selected = [candidates[i] for i in picked_indices]
    exposure: dict[str, float] = {s: 0.0 for s in min_shares}
    for rank_idx, item in enumerate(selected):
        exposure[item.subject_code] = exposure.get(item.subject_code, 0.0) + float(weights[rank_idx])

    if mode == "per_slate":
        met = all(exposure.get(s, 0.0) / total_e >= share - 1e-6 for s, share in min_shares.items())
    else:
        cum = cumulative_exposure or {}
        new_totals = {s: float(cum.get(s, 0.0)) + exposure.get(s, 0.0) for s in min_shares}
        grand_total = float(sum(new_totals.values()))
        met = all(
            (new_totals[s] / max(grand_total, 1e-12)) >= share - 1e-6
            for s, share in min_shares.items()
        )

    return RerankResult(
        selected=selected,
        position_weights=[round(float(w), 6) for w in weights],
        solver_status=status,
        solver_ms=elapsed_ms,
        mode=mode,
        constraint_met=met,
        subject_exposure=exposure,
    )


def rerank_cohort(
    user_candidate_pools: dict[str, list[CandidateItem]],
    min_shares: Mapping[str, float],
    top_k: int = 10,
    mode: str = "rolling_budget",
) -> tuple[dict[str, RerankResult], dict[str, float], float, bool]:
    """Sequentially re-rank a cohort of users while maintaining exact rolling DCG exposure totals.

    Returns (per_user_results, cohort_subject_shares, avg_solver_ms, all_constraints_met).
    """
    if not user_candidate_pools:
        return {}, {s: 0.0 for s in min_shares}, 0.0, False

    cum_exposure: dict[str, float] = {s: 0.0 for s in min_shares}
    results: dict[str, RerankResult] = {}
    latencies: list[float] = []

    for user_hash, pool in user_candidate_pools.items():
        res = rerank_single_slate(
            candidates=pool,
            min_shares=min_shares,
            top_k=top_k,
            mode=mode,
            cumulative_exposure=cum_exposure if mode == "rolling_budget" else None,
        )
        results[user_hash] = res
        latencies.append(res.solver_ms)
        for subj, w in res.subject_exposure.items():
            cum_exposure[subj] = cum_exposure.get(subj, 0.0) + w

    grand_total = float(sum(cum_exposure.values()))
    shares = {s: cum_exposure.get(s, 0.0) / max(grand_total, 1e-12) for s in min_shares}
    all_met = all(shares[s] >= req - 1e-6 for s, req in min_shares.items())
    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    return results, shares, round(avg_ms, 3), all_met
