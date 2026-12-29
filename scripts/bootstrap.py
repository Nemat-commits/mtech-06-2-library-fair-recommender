"""Idempotent startup bootstrap: migrate -> seed synthetic data -> train F1/F3 -> run F4 sweep."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_synthetic_data import generate_corpus  # noqa: E402
from src.core.config import Settings, get_settings  # noqa: E402
from src.core.db import build_engine, create_session_factory  # noqa: E402
from src.core.db_models import ColdStartModel, TradeoffEvaluation  # noqa: E402
from src.services.data_loader import seed_database_from_csv  # noqa: E402
from src.services.recommender_service import RecommenderService  # noqa: E402
from sqlalchemy import func, select  # noqa: E402


def run_bootstrap(settings: Settings | None = None, eval_users: int = 250) -> dict[str, object]:
    cfg = settings or get_settings()

    # Ensure synthetic CSVs exist locally.
    if not (cfg.synthetic_data_dir / "loans_anon.csv").exists():
        generate_corpus(output_dir=cfg.synthetic_data_dir, seed=cfg.random_seed, salt=cfg.user_hash_salt)

    # Apply Alembic migrations (idempotent).
    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.database_url)
    command.upgrade(alembic_cfg, "head")

    engine = build_engine(cfg.database_url)
    session_factory = create_session_factory(engine)
    service = RecommenderService(cfg)

    report: dict[str, object] = {}
    with session_factory() as db:
        report["seed"] = seed_database_from_csv(db, cfg.synthetic_data_dir)
        has_model = int(db.scalar(select(func.count(ColdStartModel.id))) or 0) > 0
        if not has_model:
            report["train"] = service.train_model(
                db,
                factors=cfg.default_als_factors,
                regularization=cfg.default_als_regularization,
                alpha=cfg.default_als_alpha,
                iterations=cfg.default_als_iterations,
                seed=cfg.random_seed,
            )
        else:
            service.load_latest_from_disk(db)
            report["train"] = {"skipped": True}

        has_eval = int(db.scalar(select(func.count(TradeoffEvaluation.id))) or 0) > 0
        if not has_eval:
            ev = service.run_tradeoff_analysis(db, top_k=10, eval_users=eval_users, seed=cfg.random_seed)
            report["tradeoff"] = {
                "run_id": ev["run_id"],
                "eval_users_count": ev["eval_users_count"],
                "popularity_baseline": ev["popularity_baseline"],
                "artifacts": ev.get("artifacts", {}),
            }
        else:
            report["tradeoff"] = {"skipped": True}

    engine.dispose()
    return report


def main() -> None:
    print(json.dumps(run_bootstrap(), indent=2))


if __name__ == "__main__":
    main()
