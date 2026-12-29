"""FastAPI application exposing Project 06.2 REST API and offline-ready web UI."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc, func, select, text
from sqlalchemy.orm import Session

from src.api.schemas import (
    CreateBookRequest,
    RecommendationRequest,
    TradeoffRequest,
    TrainRequest,
)
from src.core.config import Settings, get_settings
from src.core.db import Base, build_engine, create_session_factory
from src.core.db_models import (
    Book,
    BookFactor,
    ColdStartModel,
    LoanAnon,
    ModelRun,
    Subject,
    TradeoffEvaluation,
)
from src.core.errors import AppError, ResourceNotFoundError
from src.core.security import safe_artifact_path
from src.services.recommender_service import RecommenderService

logger = logging.getLogger("library_fair_recommender")
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(
    settings: Settings | None = None,
    *,
    init_schema: bool = False,
) -> FastAPI:
    cfg = settings or get_settings()
    engine = build_engine(cfg.database_url)
    session_factory = create_session_factory(engine)
    service = RecommenderService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if init_schema:
            Base.metadata.create_all(bind=engine)
        if cfg.auto_bootstrap:
            try:
                from scripts.bootstrap import run_bootstrap

                run_bootstrap(settings=cfg)
            except Exception as exc:  # pragma: no cover - logged for container debugging
                logger.warning("Auto-bootstrap skipped or failed: %s", exc)
        with session_factory() as db:
            service.load_latest_from_disk(db)
        yield
        engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Project 06.2 — Implicit wALS library recommender with exact HiGHS MILP "
            "exposure constraints, TF-IDF+Ridge cold-start projection, and accuracy-vs-fairness analysis."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.service = service

    def get_db() -> Any:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "VALIDATION_ERROR",
                "message": "Request payload failed schema validation.",
                "details": {"errors": exc.errors()},
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        corr_id = uuid.uuid4().hex[:10]
        logger.exception("Unhandled error [%s]: %s", corr_id, exc)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected server error occurred.",
                "details": {"correlation_id": corr_id},
            },
        )

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/v1/health")
    def health(db: Session = Depends(get_db)) -> dict[str, Any]:
        db.execute(text("SELECT 1"))
        books_count = int(db.scalar(select(func.count(Book.book_id))) or 0)
        cold_count = int(db.scalar(select(func.count(Book.book_id)).where(Book.is_new_arrival.is_(True))) or 0)
        loans_count = int(db.scalar(select(func.count()).select_from(LoanAnon)) or 0)
        latest_run = db.scalar(
            select(ModelRun)
            .where(ModelRun.algorithm == "wals", ModelRun.status == "completed")
            .order_by(desc(ModelRun.finished_at))
            .limit(1)
        )
        return {
            "status": "ok",
            "db_connected": True,
            "model_version": latest_run.model_version if latest_run else None,
            "books_count": books_count,
            "cold_start_count": cold_count,
            "loans_count": loans_count,
            "privacy_mode": "synthetic_hmac_sha256_zero_pii",
        }

    @app.get("/api/v1/subjects")
    def list_subjects(db: Session = Depends(get_db)) -> dict[str, Any]:
        subjects = list(db.scalars(select(Subject).order_by(Subject.code)).all())
        book_counts = dict(
            db.execute(select(Book.subject_id, func.count(Book.book_id)).group_by(Book.subject_id)).all()
        )
        loan_counts = dict(
            db.execute(
                select(Book.subject_id, func.coalesce(func.sum(LoanAnon.count), 0))
                .outerjoin(LoanAnon, LoanAnon.book_id == Book.book_id)
                .group_by(Book.subject_id)
            ).all()
        )
        total_loans = float(sum(float(v) for v in loan_counts.values()))
        items = [
            {
                "id": s.id,
                "code": s.code,
                "name": s.name,
                "department_tier": s.department_tier,
                "default_min_share": s.default_min_share,
                "book_count": int(book_counts.get(s.id, 0)),
                "loan_events": int(loan_counts.get(s.id, 0)),
                "loan_share": round(float(loan_counts.get(s.id, 0)) / max(total_loans, 1.0), 4),
            }
            for s in subjects
        ]
        return {"subjects": items, "total_loan_events": int(total_loans)}

    @app.get("/api/v1/sample-patrons")
    def sample_patrons(db: Session = Depends(get_db)) -> dict[str, Any]:
        """Return a few anonymised hashed patrons (zero PII) so reviewers can test UI easily."""
        rows = db.execute(
            select(LoanAnon.user_hash, func.count(LoanAnon.book_id).label("n_books"))
            .where(LoanAnon.split == "train")
            .group_by(LoanAnon.user_hash)
            .order_by(desc(text("n_books")), LoanAnon.user_hash)
            .limit(8)
        ).all()
        patrons = [
            {"user_hash": uh, "label": f"Hashed Patron #{i} ({nb} train loans)", "train_books": int(nb)}
            for i, (uh, nb) in enumerate(rows, start=1)
        ]
        return {"patrons": patrons}

    @app.get("/api/v1/books")
    def list_books(
        subject_code: str | None = Query(default=None),
        cold_start_only: bool = Query(default=False),
        q: str | None = Query(default=None, max_length=120),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        latest_ver = db.scalar(
            select(ModelRun.model_version)
            .where(ModelRun.algorithm == "wals", ModelRun.status == "completed")
            .order_by(desc(ModelRun.finished_at))
            .limit(1)
        )
        stmt = select(Book, Subject).join(Subject, Book.subject_id == Subject.id)
        if subject_code:
            stmt = stmt.where(Subject.code == subject_code.upper())
        if cold_start_only:
            stmt = stmt.where(Book.is_new_arrival.is_(True))
        if q:
            like = f"%{q.strip()}%"
            stmt = stmt.where((Book.title.ilike(like)) | (Book.keywords.ilike(like)) | (Book.book_id.ilike(like)))

        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = int(db.scalar(count_stmt) or 0)
        rows = db.execute(stmt.order_by(Book.is_new_arrival.desc(), Book.book_id).offset(offset).limit(limit)).all()

        factor_map: dict[str, bool] = {}
        if latest_ver and rows:
            b_ids = [b.book_id for b, _s in rows]
            factor_map = dict(
                db.execute(
                    select(BookFactor.book_id, BookFactor.is_cold_start).where(
                        BookFactor.model_version == latest_ver,
                        BookFactor.book_id.in_(b_ids),
                    )
                ).all()
            )
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "model_version": latest_ver,
            "items": [
                {
                    "book_id": b.book_id,
                    "title": b.title,
                    "author_anon": b.author_anon,
                    "subject_code": s.code,
                    "subject_name": s.name,
                    "keywords": b.keywords,
                    "publication_year": b.publication_year,
                    "is_new_arrival": b.is_new_arrival,
                    "has_factor_vector": b.book_id in factor_map,
                    "is_cold_start": bool(factor_map.get(b.book_id, b.is_new_arrival)),
                }
                for b, s in rows
            ],
        }

    @app.post("/api/v1/books", status_code=201)
    def create_book(payload: CreateBookRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return service.add_book_and_project(
            session=db,
            title=payload.title,
            author_anon=payload.author_anon,
            subject_code=payload.subject_code,
            keywords=payload.keywords,
            description=payload.description,
            publication_year=payload.publication_year,
            book_id=payload.book_id,
        )

    @app.post("/api/v1/books/project-cold-start")
    def project_cold_start(db: Session = Depends(get_db)) -> dict[str, Any]:
        return service.project_unprojected_cold_start(db)

    @app.post("/api/v1/train")
    def train(payload: TrainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return service.train_model(
            session=db,
            factors=payload.factors,
            regularization=payload.regularization,
            alpha=payload.alpha,
            iterations=payload.iterations,
            seed=payload.seed,
            confidence_mode=payload.confidence_mode,
        )

    @app.get("/api/v1/models/latest")
    def latest_model(db: Session = Depends(get_db)) -> dict[str, Any]:
        run = db.scalar(
            select(ModelRun)
            .where(ModelRun.algorithm == "wals", ModelRun.status == "completed")
            .order_by(desc(ModelRun.finished_at))
            .limit(1)
        )
        if not run:
            raise ResourceNotFoundError("No completed wALS model found.")
        cs = db.scalar(select(ColdStartModel).where(ColdStartModel.model_version == run.model_version))
        return {
            "run_id": run.run_id,
            "model_version": run.model_version,
            "hyperparams": run.hyperparams_json,
            "metrics": run.metrics_json,
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            "cold_start_model": {
                "feature_pipeline": cs.feature_pipeline,
                "ridge_alpha": cs.ridge_alpha,
                "val_cosine_sim": cs.val_cosine_sim,
                "val_rmse": cs.val_rmse,
            }
            if cs
            else None,
        }

    @app.post("/api/v1/recommendations")
    def recommendations(payload: RecommendationRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return service.recommend(
            session=db,
            user_hash=payload.user_hash,
            patron_token=payload.patron_token,
            top_k=payload.top_k,
            mode=payload.mode,
            min_subject_share=payload.min_subject_share,
            subject_floors=payload.subject_floors,
            exclude_seen=payload.exclude_seen,
            compare_unconstrained=payload.compare_unconstrained,
            cold_start_boost=payload.cold_start_boost,
        )

    @app.get("/api/v1/exposure")
    def exposure(
        run_id: str | None = Query(default=None),
        window_last_n: int = Query(default=100, ge=1, le=1000),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        return service.get_exposure_snapshot(db, run_id=run_id, window_last_n=window_last_n)

    @app.post("/api/v1/evaluation/tradeoff")
    def run_tradeoff(payload: TradeoffRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return service.run_tradeoff_analysis(
            session=db,
            min_shares=payload.min_shares,
            top_k=payload.top_k,
            eval_users=payload.eval_users,
            seed=payload.seed,
        )

    @app.get("/api/v1/evaluation/tradeoff/latest")
    def latest_tradeoff(db: Session = Depends(get_db)) -> dict[str, Any]:
        json_path = cfg.artifacts_dir / "tradeoff_results.json"
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            return data
        run = db.scalar(
            select(ModelRun)
            .where(ModelRun.algorithm == "tradeoff_sweep", ModelRun.status == "completed")
            .order_by(desc(ModelRun.finished_at))
            .limit(1)
        )
        if not run:
            raise ResourceNotFoundError("No trade-off evaluation has been run yet.")
        pts = list(
            db.scalars(
                select(TradeoffEvaluation)
                .where(TradeoffEvaluation.run_id == run.run_id)
                .order_by(TradeoffEvaluation.min_subject_share)
            ).all()
        )
        return {
            "run_id": run.run_id,
            "model_version": run.model_version,
            "popularity_baseline": run.metrics_json.get("popularity_baseline", {}),
            "points": [
                {
                    "constraint_label": p.constraint_label,
                    "min_subject_share": p.min_subject_share,
                    "recall_at_10": p.recall_at_10,
                    "ndcg_at_10": p.ndcg_at_10,
                    "popularity_recall_at_10": p.popularity_recall_at_10,
                    "subject_coverage": p.subject_coverage,
                    "item_coverage": p.item_coverage,
                    "gini_exposure": p.gini_exposure,
                    "min_observed_share": p.min_observed_share,
                    "feasible": p.feasible,
                    "avg_solver_ms": p.avg_solver_ms,
                }
                for p in pts
            ],
        }

    @app.get("/api/v1/evaluation/artifacts/{filename}")
    def download_artifact(filename: str) -> FileResponse:
        target = safe_artifact_path(cfg.artifacts_dir, filename)
        if not target.exists():
            raise ResourceNotFoundError(f"Artifact '{filename}' has not been generated yet.")
        return FileResponse(target, filename=target.name)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
