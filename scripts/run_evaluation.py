"""Standalone CLI evaluation exporting F1/F2/F3/F4 real metrics and PNG/CSV/JSON artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bootstrap import run_bootstrap  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.db import build_engine, create_session_factory  # noqa: E402
from src.services.recommender_service import RecommenderService  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Project 06.2 evaluation suite.")
    parser.add_argument("--eval-users", type=int, default=250)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = get_settings()
    run_bootstrap(settings=cfg, eval_users=args.eval_users)

    engine = build_engine(cfg.database_url)
    factory = create_session_factory(engine)
    service = RecommenderService(cfg)
    with factory() as db:
        service.load_latest_from_disk(db)
        model_info = service.ensure_loaded(db)
        version, wals, projector = model_info
        tradeoff = service.run_tradeoff_analysis(
            db, top_k=args.top_k, eval_users=args.eval_users, seed=args.seed
        )

    engine.dispose()
    summary = {
        "model_version": version,
        "warm_books": len(wals.item_ids),
        "warm_users": len(wals.user_ids),
        "factors": wals.factors,
        "cold_start": {
            "ridge_alpha": projector.alpha,
            "val_cosine_sim": projector.val_cosine_sim,
            "raw_val_cosine_sim": projector.raw_val_cosine_sim,
            "val_rmse": projector.val_rmse,
        },
        "popularity_baseline": tradeoff["popularity_baseline"],
        "tradeoff_points_summary": [
            {
                "label": p["constraint_label"],
                "floor": p["min_subject_share"],
                "recall@10": p["recall_at_10"],
                "ndcg@10": p["ndcg_at_10"],
                "subj_cov": p["subject_coverage"],
                "item_cov": p["item_coverage"],
                "gini": p["gini_exposure"],
                "min_obs_share": p["min_observed_share"],
                "feasible": p["feasible"],
                "constraint_met": p["constraint_met"],
                "avg_ms": p["avg_solver_ms"],
                "cold_impressions": p["cold_start_impressions"],
            }
            for p in tradeoff["points"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
