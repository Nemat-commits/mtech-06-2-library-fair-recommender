"""F4: Full accuracy-vs-exposure trade-off sweep across MILP constraint strengths."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.core.errors import InfeasibleExposureConstraintError
from src.evaluation.metrics import (
    gini_coefficient,
    item_coverage,
    min_observed_share,
    ndcg_at_k,
    recall_at_k,
    subject_coverage,
)
from src.evaluation.plots import render_subject_skew_comparison, render_tradeoff_curve
from src.models.als_trainer import WALSTrainedModel
from src.models.popularity_baseline import PopularityBaseline
from src.reranker.constraints import position_exposure_weights, resolve_subject_min_shares
from src.reranker.milp_reranker import CandidateItem, build_candidate_pool, rerank_cohort


DEFAULT_MIN_SHARE_GRID: list[float] = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.083, 0.10]


def evaluate_popularity_baseline(
    baseline: PopularityBaseline,
    item_subject_map: dict[str, str],
    eval_users: list[str],
    user_seen_train: dict[str, set[int]],
    user_test_relevant: dict[str, set[str]],
    all_subjects: list[str],
    total_catalogue_size: int,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute held-out Recall@K, NDCG@K, coverage, Gini, and subject shares for popularity baseline."""
    weights = position_exposure_weights(top_k)
    recalls: list[float] = []
    ndcgs: list[float] = []
    rec_lists: list[list[str]] = []
    exposures = {s: 0.0 for s in all_subjects}

    for user_hash in eval_users:
        relevant = user_test_relevant.get(user_hash, set())
        if not relevant:
            continue
        seen_idx = user_seen_train.get(user_hash, set())
        top_idx = baseline.top_k_indices(top_k, seen_item_indices=seen_idx)
        rec_ids = [baseline.item_ids[i] for i in top_idx]
        rec_lists.append(rec_ids)
        recalls.append(recall_at_k(rec_ids, relevant, k=top_k))
        ndcgs.append(ndcg_at_k(rec_ids, relevant, k=top_k))
        for rank_i, book_id in enumerate(rec_ids):
            subj = item_subject_map[book_id]
            exposures[subj] += float(weights[rank_i])

    total_exp = float(sum(exposures.values()))
    shares = {s: exposures[s] / max(total_exp, 1e-12) for s in all_subjects}
    return {
        "recall_at_10": round(float(np.mean(recalls)), 6) if recalls else 0.0,
        "ndcg_at_10": round(float(np.mean(ndcgs)), 6) if ndcgs else 0.0,
        "subject_coverage": round(subject_coverage(exposures, all_subjects), 6),
        "item_coverage": round(item_coverage(rec_lists, total_catalogue_size), 6),
        "gini_exposure": round(gini_coefficient([exposures[s] for s in all_subjects]), 6),
        "min_observed_share": round(min_observed_share(shares, all_subjects), 6),
        "subject_shares": {s: round(shares[s], 6) for s in all_subjects},
    }


def run_tradeoff_sweep(
    wals_model: WALSTrainedModel,
    all_book_ids: list[str],
    all_item_vectors: np.ndarray,
    item_subject_map: dict[str, str],
    cold_start_book_ids: set[str],
    all_subjects: list[str],
    loan_shares_by_subject: dict[str, float],
    user_seen_train_ids: dict[str, set[str]],
    user_test_relevant: dict[str, set[str]],
    min_share_grid: list[float] | None = None,
    top_k: int = 10,
    eval_users_limit: int = 250,
    seed: int = 42,
    artifacts_dir: Path | None = None,
    top_overall_pool: int = 45,
    min_per_subject_pool: int = 4,
) -> dict[str, Any]:
    """Run F4 sweep across constraint floors, exporting PNG/CSV/JSON artifacts."""
    grid = list(min_share_grid) if min_share_grid is not None else list(DEFAULT_MIN_SHARE_GRID)

    # Select deterministic sample of warm users that have held-out test interactions.
    eligible_users = sorted(
        u for u in wals_model.user_to_idx if len(user_test_relevant.get(u, set())) > 0
    )
    rng = np.random.default_rng(seed)
    if len(eligible_users) > eval_users_limit:
        chosen_idx = sorted(rng.choice(len(eligible_users), size=eval_users_limit, replace=False).tolist())
        eval_users = [eligible_users[i] for i in chosen_idx]
    else:
        eval_users = eligible_users

    # Popularity baseline strictly over warm training items.
    baseline = PopularityBaseline.fit(wals_model.item_ids, wals_model.train_matrix_csr)
    user_seen_warm_idx = {
        u: {wals_model.item_to_idx[b] for b in user_seen_train_ids.get(u, set()) if b in wals_model.item_to_idx}
        for u in eval_users
    }
    pop_metrics = evaluate_popularity_baseline(
        baseline=baseline,
        item_subject_map=item_subject_map,
        eval_users=eval_users,
        user_seen_train=user_seen_warm_idx,
        user_test_relevant=user_test_relevant,
        all_subjects=all_subjects,
        total_catalogue_size=len(all_book_ids),
        top_k=top_k,
    )

    # Precompute candidate pools once across warm + projected cold-start books for speed & fairness.
    user_pools: dict[str, list[CandidateItem]] = {}
    book_index_by_id = {b: i for i, b in enumerate(all_book_ids)}
    for u in eval_users:
        u_idx = wals_model.user_to_idx[u]
        scores = all_item_vectors @ wals_model.user_factors[u_idx]
        seen_ids = user_seen_train_ids.get(u, set())
        all_candidates: list[CandidateItem] = []
        for b_id in all_book_ids:
            if b_id in seen_ids:
                continue
            i_idx = book_index_by_id[b_id]
            all_candidates.append(
                CandidateItem(
                    book_id=b_id,
                    subject_code=item_subject_map[b_id],
                    raw_score=float(scores[i_idx]),
                    is_cold_start=(b_id in cold_start_book_ids),
                )
            )
        user_pools[u] = build_candidate_pool(
            all_candidates,
            top_overall=top_overall_pool,
            min_per_subject=min_per_subject_pool,
        )

    points: list[dict[str, Any]] = []
    unconstrained_shares: dict[str, float] = {s: 0.0 for s in all_subjects}
    ref_fair_shares: dict[str, float] = {s: 0.0 for s in all_subjects}
    ref_floor = 0.04
    cold_start_hits_by_point: dict[str, int] = {}

    for floor in grid:
        label = "unconstrained" if floor == 0.0 else f"min_{floor*100:.1f}pct"
        min_shares = resolve_subject_min_shares(all_subjects, floor)
        try:
            cohort_res, shares, avg_ms, all_met = rerank_cohort(
                user_candidate_pools=user_pools,
                min_shares=min_shares,
                top_k=top_k,
                mode="rolling_budget",
            )
        except InfeasibleExposureConstraintError:
            points.append(
                {
                    "constraint_label": label,
                    "min_subject_share": round(float(floor), 6),
                    "recall_at_10": None,
                    "ndcg_at_10": None,
                    "popularity_recall_at_10": pop_metrics["recall_at_10"],
                    "subject_coverage": None,
                    "item_coverage": None,
                    "gini_exposure": None,
                    "min_observed_share": None,
                    "feasible": False,
                    "constraint_met": False,
                    "avg_solver_ms": None,
                    "cold_start_impressions": 0,
                    "subject_shares": {},
                }
            )
            continue

        recalls: list[float] = []
        ndcgs: list[float] = []
        rec_lists: list[list[str]] = []
        cold_impressions = 0
        for u, res in cohort_res.items():
            rec_ids = [c.book_id for c in res.selected]
            rec_lists.append(rec_ids)
            cold_impressions += sum(1 for c in res.selected if c.is_cold_start)
            rel = user_test_relevant[u]
            recalls.append(recall_at_k(rec_ids, rel, k=top_k))
            ndcgs.append(ndcg_at_k(rec_ids, rel, k=top_k))

        exp_vals = [shares[s] for s in all_subjects]
        point = {
            "constraint_label": label,
            "min_subject_share": round(float(floor), 6),
            "recall_at_10": round(float(np.mean(recalls)), 6),
            "ndcg_at_10": round(float(np.mean(ndcgs)), 6),
            "popularity_recall_at_10": pop_metrics["recall_at_10"],
            "subject_coverage": round(subject_coverage(shares, all_subjects), 6),
            "item_coverage": round(item_coverage(rec_lists, len(all_book_ids)), 6),
            "gini_exposure": round(gini_coefficient(exp_vals), 6),
            "min_observed_share": round(min_observed_share(shares, all_subjects), 6),
            "feasible": True,
            "constraint_met": bool(all_met),
            "avg_solver_ms": avg_ms,
            "cold_start_impressions": cold_impressions,
            "subject_shares": {s: round(shares[s], 6) for s in all_subjects},
        }
        points.append(point)
        cold_start_hits_by_point[label] = cold_impressions
        if floor == 0.0:
            unconstrained_shares = dict(shares)
        if abs(floor - ref_floor) < 1e-6:
            ref_fair_shares = dict(shares)

    if not any(v > 0 for v in ref_fair_shares.values()):
        feasible_pts = [p for p in points if p["feasible"] and p["min_subject_share"] > 0]
        if feasible_pts:
            mid = feasible_pts[len(feasible_pts) // 2]
            ref_fair_shares = dict(mid["subject_shares"])
            ref_floor = float(mid["min_subject_share"])

    payload: dict[str, Any] = {
        "eval_users_count": len(eval_users),
        "top_k": top_k,
        "subjects": all_subjects,
        "popularity_baseline": pop_metrics,
        "points": points,
        "reference_floor": ref_floor,
        "cold_start_impressions_by_point": cold_start_hits_by_point,
    }

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        curve_path = render_tradeoff_curve(points, pop_metrics, artifacts_dir / "tradeoff_curve.png")
        skew_path = render_subject_skew_comparison(
            subject_codes=all_subjects,
            loan_shares=[loan_shares_by_subject.get(s, 0.0) for s in all_subjects],
            unconstrained_shares=[unconstrained_shares.get(s, 0.0) for s in all_subjects],
            fair_shares=[ref_fair_shares.get(s, 0.0) for s in all_subjects],
            target_floor=ref_floor,
            output_path=artifacts_dir / "subject_skew.png",
        )
        csv_path = artifacts_dir / "tradeoff_results.csv"
        fieldnames = [
            "constraint_label",
            "min_subject_share",
            "recall_at_10",
            "ndcg_at_10",
            "popularity_recall_at_10",
            "subject_coverage",
            "item_coverage",
            "gini_exposure",
            "min_observed_share",
            "feasible",
            "constraint_met",
            "avg_solver_ms",
            "cold_start_impressions",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            # Fixed LF line terminator so exported CSVs are byte-stable across platforms.
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for p in points:
                writer.writerow({k: p[k] for k in fieldnames})

        json_path = artifacts_dir / "tradeoff_results.json"
        payload["artifacts"] = {
            "plot_png": str(curve_path.name),
            "skew_png": str(skew_path.name),
            "csv_path": str(csv_path.name),
            "json_path": str(json_path.name),
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
