"""Core service orchestrating F1 training, F2 MILP re-ranking, F3 cold-start, and F4 trade-off."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.core.config import Settings
from src.core.db_models import (
    Book,
    BookFactor,
    ColdStartModel,
    ExposureLog,
    LoanAnon,
    ModelRun,
    RecommendationEvent,
    Subject,
    TradeoffEvaluation,
)
from src.core.errors import ConflictError, ModelNotReadyError, ResourceNotFoundError
from src.core.security import resolve_user_hash
from src.evaluation.metrics import gini_coefficient, ndcg_at_k, recall_at_k
from src.evaluation.tradeoff import evaluate_popularity_baseline, run_tradeoff_sweep
from src.models.als_trainer import ConfidenceMode, WALSTrainedModel, train_wals
from src.models.cold_start import ColdStartProjector, fit_cold_start_projector
from src.models.popularity_baseline import PopularityBaseline
from src.reranker.constraints import resolve_subject_min_shares, validate_exposure_constraints
from src.reranker.milp_reranker import CandidateItem, build_candidate_pool, rerank_single_slate


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_run_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class RecommenderService:
    """Thread-safe service caching the active wALS model & cold-start projector backed by DB."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.artifacts_dir: Path = settings.artifacts_dir
        self._lock = threading.RLock()
        self._active_version: str | None = None
        self._wals_model: WALSTrainedModel | None = None
        self._cold_projector: ColdStartProjector | None = None

    def _model_artifact_path(self, version: str) -> Path:
        return self.artifacts_dir / "models" / f"{version}_wals.joblib"

    def _cold_artifact_path(self, version: str) -> Path:
        return self.artifacts_dir / "models" / f"{version}_cold_start.joblib"

    def load_latest_from_disk(self, session: Session) -> bool:
        """Load the latest completed wALS + cold-start artifacts if present."""
        run = session.scalar(
            select(ModelRun)
            .where(ModelRun.algorithm == "wals", ModelRun.status == "completed")
            .order_by(desc(ModelRun.finished_at), desc(ModelRun.started_at))
            .limit(1)
        )
        if not run:
            return False
        wals_path = self._model_artifact_path(run.model_version)
        cold_path = self._cold_artifact_path(run.model_version)
        if not (wals_path.exists() and cold_path.exists()):
            return False
        with self._lock:
            self._wals_model = joblib.load(wals_path)
            self._cold_projector = ColdStartProjector.load(cold_path)
            self._active_version = run.model_version
        return True

    def ensure_loaded(self, session: Session) -> tuple[str, WALSTrainedModel, ColdStartProjector]:
        with self._lock:
            if self._wals_model is None or self._cold_projector is None or self._active_version is None:
                if not self.load_latest_from_disk(session):
                    raise ModelNotReadyError(
                        "No trained model is available yet. Run POST /api/v1/train first."
                    )
            assert self._active_version is not None
            assert self._wals_model is not None
            assert self._cold_projector is not None
            return self._active_version, self._wals_model, self._cold_projector

    def _fetch_book_dicts(self, session: Session) -> list[dict[str, Any]]:
        rows = session.execute(
            select(Book, Subject)
            .join(Subject, Book.subject_id == Subject.id)
            .order_by(Book.book_id)
        ).all()
        return [
            {
                "book_id": b.book_id,
                "title": b.title,
                "author_anon": b.author_anon,
                "subject_id": s.id,
                "subject_code": s.code,
                "subject_name": s.name,
                "keywords": b.keywords,
                "description": b.description,
                "publication_year": b.publication_year,
                "is_new_arrival": b.is_new_arrival,
            }
            for b, s in rows
        ]

    def _load_splits(
        self, session: Session
    ) -> tuple[list[LoanAnon], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
        loans = list(session.scalars(select(LoanAnon)).all())
        train_loans: list[LoanAnon] = []
        seen_train: dict[str, set[str]] = {}
        val_rel: dict[str, set[str]] = {}
        test_rel: dict[str, set[str]] = {}
        for ln in loans:
            if ln.split == "train":
                train_loans.append(ln)
                seen_train.setdefault(ln.user_hash, set()).add(ln.book_id)
            elif ln.split == "val":
                val_rel.setdefault(ln.user_hash, set()).add(ln.book_id)
            else:
                test_rel.setdefault(ln.user_hash, set()).add(ln.book_id)
        return train_loans, seen_train, val_rel, test_rel

    def _compute_subject_loan_shares(self, session: Session) -> dict[str, float]:
        rows = session.execute(
            select(Subject.code, func.coalesce(func.sum(LoanAnon.count), 0))
            .outerjoin(Book, Book.subject_id == Subject.id)
            .outerjoin(LoanAnon, LoanAnon.book_id == Book.book_id)
            .group_by(Subject.code)
        ).all()
        totals = {code: float(cnt) for code, cnt in rows}
        grand = float(sum(totals.values()))
        return {code: (val / grand if grand > 0 else 0.0) for code, val in totals.items()}

    def train_model(
        self,
        session: Session,
        factors: int = 32,
        regularization: float = 0.05,
        alpha: float = 20.0,
        iterations: int = 20,
        seed: int = 42,
        confidence_mode: ConfidenceMode = "linear",
    ) -> dict[str, Any]:
        """Train F1 wALS model + fit/project F3 cold-start model, persisting all factors."""
        t0 = time.perf_counter()
        train_loans, seen_train, val_rel, test_rel = self._load_splits(session)
        if not train_loans:
            raise ConflictError("loans_anon has no training rows. Seed synthetic data before training.")

        run_id = _new_run_id("train")
        model_version = f"wals-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        run_record = ModelRun(
            run_id=run_id,
            model_version=model_version,
            algorithm="wals",
            hyperparams_json={
                "factors": factors,
                "regularization": regularization,
                "alpha": alpha,
                "iterations": iterations,
                "seed": seed,
                "confidence_mode": confidence_mode,
            },
            constraint_config_json={},
            status="running",
            metrics_json={},
            started_at=_utcnow(),
        )
        session.add(run_record)
        session.flush()

        user_ids = sorted({ln.user_hash for ln in train_loans})
        item_ids = sorted({ln.book_id for ln in train_loans})
        u_map = {u: i for i, u in enumerate(user_ids)}
        i_map = {b: i for i, b in enumerate(item_ids)}
        rows = np.array([u_map[ln.user_hash] for ln in train_loans], dtype=np.int32)
        cols = np.array([i_map[ln.book_id] for ln in train_loans], dtype=np.int32)
        counts = np.array([ln.count for ln in train_loans], dtype=np.float32)

        wals = train_wals(
            user_ids=user_ids,
            item_ids=item_ids,
            rows=rows,
            cols=cols,
            counts=counts,
            factors=factors,
            regularization=regularization,
            alpha=alpha,
            iterations=iterations,
            seed=seed,
            confidence_mode=confidence_mode,
        )

        # Evaluate warm validation & test Recall@10 vs. popularity baseline (unconstrained F1).
        book_dicts = self._fetch_book_dicts(session)
        book_by_id = {b["book_id"]: b for b in book_dicts}
        all_subjects = sorted({b["subject_code"] for b in book_dicts})
        item_subj_map = {b["book_id"]: b["subject_code"] for b in book_dicts}

        baseline = PopularityBaseline.fit(wals.item_ids, wals.train_matrix_csr)
        val_recalls, val_ndcgs = [], []
        test_recalls, test_ndcgs = [], []
        for u_idx, u_hash in enumerate(wals.user_ids):
            scores = wals.item_factors @ wals.user_factors[u_idx]
            seen_idx = [wals.item_to_idx[b] for b in seen_train.get(u_hash, set()) if b in wals.item_to_idx]
            masked = scores.copy()
            for idx in seen_idx:
                masked[idx] = -np.inf
            top10 = [wals.item_ids[i] for i in np.argsort(-masked)[:10]]
            if u_hash in val_rel:
                val_recalls.append(recall_at_k(top10, val_rel[u_hash], 10))
                val_ndcgs.append(ndcg_at_k(top10, val_rel[u_hash], 10))
            if u_hash in test_rel:
                test_recalls.append(recall_at_k(top10, test_rel[u_hash], 10))
                test_ndcgs.append(ndcg_at_k(top10, test_rel[u_hash], 10))

        pop_eval_users = [u for u in wals.user_ids if u in test_rel]
        pop_seen_idx = {
            u: {wals.item_to_idx[b] for b in seen_train.get(u, set()) if b in wals.item_to_idx}
            for u in pop_eval_users
        }
        pop_metrics = evaluate_popularity_baseline(
            baseline=baseline,
            item_subject_map=item_subj_map,
            eval_users=pop_eval_users,
            user_seen_train=pop_seen_idx,
            user_test_relevant=test_rel,
            all_subjects=all_subjects,
            total_catalogue_size=len(book_dicts),
            top_k=10,
        )

        # Fit F3 cold-start projector strictly on warm books & project all zero-loan books.
        warm_items = [book_by_id[b_id] for b_id in wals.item_ids if b_id in book_by_id]
        warm_vectors = wals.item_factors
        projector = fit_cold_start_projector(warm_items=warm_items, warm_factors=warm_vectors, seed=seed)
        cold_items = [b for b in book_dicts if b["book_id"] not in wals.item_to_idx]
        cold_vectors = projector.project(cold_items)

        # Save binary artifacts for instant reload & cold-start live ingestion.
        wals_path = self._model_artifact_path(model_version)
        cold_path = self._cold_artifact_path(model_version)
        wals_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(wals, wals_path)
        projector.save(cold_path)

        # Persist book_factors (warm + cold-start) and cold_start_models metadata.
        now = _utcnow()
        factor_rows: list[BookFactor] = []
        for idx, b_id in enumerate(wals.item_ids):
            factor_rows.append(
                BookFactor(
                    book_id=b_id,
                    model_version=model_version,
                    vector=[round(float(v), 6) for v in warm_vectors[idx]],
                    is_cold_start=False,
                    updated_at=now,
                )
            )
        for idx, item in enumerate(cold_items):
            factor_rows.append(
                BookFactor(
                    book_id=item["book_id"],
                    model_version=model_version,
                    vector=[round(float(v), 6) for v in cold_vectors[idx]],
                    is_cold_start=True,
                    updated_at=now,
                )
            )
        session.add_all(factor_rows)
        session.add(
            ColdStartModel(
                model_version=model_version,
                feature_pipeline="tfidf(1-2,max=3000)+onehot(subject)+ridge",
                ridge_alpha=projector.alpha,
                val_cosine_sim=projector.val_cosine_sim,
                val_rmse=projector.val_rmse,
                artifact_path=str(cold_path.as_posix()),
                created_at=now,
            )
        )

        duration_s = round(time.perf_counter() - t0, 3)
        metrics = {
            "train_loans": len(train_loans),
            "warm_users": len(user_ids),
            "warm_books": len(item_ids),
            "cold_books_projected": len(cold_items),
            "val_recall_at_10": round(float(np.mean(val_recalls)), 6) if val_recalls else 0.0,
            "val_ndcg_at_10": round(float(np.mean(val_ndcgs)), 6) if val_ndcgs else 0.0,
            "test_recall_at_10": round(float(np.mean(test_recalls)), 6) if test_recalls else 0.0,
            "test_ndcg_at_10": round(float(np.mean(test_ndcgs)), 6) if test_ndcgs else 0.0,
            "popularity_recall_at_10": pop_metrics["recall_at_10"],
            "popularity_ndcg_at_10": pop_metrics["ndcg_at_10"],
            "cold_start_val_cosine_sim": projector.val_cosine_sim,
            "cold_start_val_rmse": projector.val_rmse,
            "cold_start_ridge_alpha": projector.alpha,
            "duration_s": duration_s,
        }
        run_record.status = "completed"
        run_record.metrics_json = metrics
        run_record.finished_at = _utcnow()
        session.commit()

        with self._lock:
            self._active_version = model_version
            self._wals_model = wals
            self._cold_projector = projector

        return {"run_id": run_id, "model_version": model_version, **metrics}

    def add_book_and_project(
        self,
        session: Session,
        title: str,
        author_anon: str,
        subject_code: str,
        keywords: str,
        description: str = "",
        publication_year: int | None = None,
        book_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert a brand-new book (zero loans) and immediately project it via F3 if trained."""
        subj = session.scalar(select(Subject).where(Subject.code == subject_code.upper()))
        if not subj:
            raise ResourceNotFoundError(f"Unknown subject_code '{subject_code}'.")

        final_id = book_id.strip() if book_id else f"BK-{subj.code}-NEW-{uuid.uuid4().hex[:6].upper()}"
        if session.get(Book, final_id):
            raise ConflictError(f"Book ID '{final_id}' already exists.")

        book = Book(
            book_id=final_id,
            title=title.strip(),
            author_anon=author_anon.strip(),
            subject_id=subj.id,
            keywords=keywords.strip(),
            description=description.strip() or f"{subj.name} new arrival covering {keywords.strip()}.",
            publication_year=publication_year or 2026,
            is_new_arrival=True,
        )
        session.add(book)
        session.flush()

        projected_dim = 0
        cold_version: str | None = None
        nearest_warm: list[dict[str, Any]] = []
        try:
            version, wals, projector = self.ensure_loaded(session)
            item_dict = {
                "book_id": book.book_id,
                "title": book.title,
                "subject_code": subj.code,
                "subject_name": subj.name,
                "keywords": book.keywords,
                "description": book.description,
            }
            vec = projector.project([item_dict])[0]
            session.add(
                BookFactor(
                    book_id=book.book_id,
                    model_version=version,
                    vector=[round(float(v), 6) for v in vec],
                    is_cold_start=True,
                    updated_at=_utcnow(),
                )
            )
            projected_dim = len(vec)
            cold_version = version

            # Surface nearest warm books in latent space for explainability in UI.
            warm_norms = np.linalg.norm(wals.item_factors, axis=1) * max(float(np.linalg.norm(vec)), 1e-12)
            sims = (wals.item_factors @ vec) / np.maximum(warm_norms, 1e-12)
            top_nn_idx = np.argsort(-sims)[:3]
            nn_ids = [wals.item_ids[int(i)] for i in top_nn_idx]
            nn_books = {b.book_id: b for b in session.scalars(select(Book).where(Book.book_id.in_(nn_ids))).all()}
            nn_subjs = {s.id: s.code for s in session.scalars(select(Subject)).all()}
            for i in top_nn_idx:
                nb = nn_books.get(wals.item_ids[int(i)])
                if nb:
                    nearest_warm.append(
                        {
                            "book_id": nb.book_id,
                            "title": nb.title,
                            "subject_code": nn_subjs.get(nb.subject_id, ""),
                            "cosine_sim": round(float(sims[int(i)]), 4),
                        }
                    )
        except ModelNotReadyError:
            pass

        session.commit()
        return {
            "book_id": book.book_id,
            "title": book.title,
            "author_anon": book.author_anon,
            "subject_code": subj.code,
            "subject_name": subj.name,
            "keywords": book.keywords,
            "is_new_arrival": True,
            "is_cold_start": True,
            "projected_factor_dim": projected_dim,
            "cold_start_model_version": cold_version,
            "nearest_warm_books": nearest_warm,
        }

    def project_unprojected_cold_start(self, session: Session) -> dict[str, Any]:
        """Project any books missing a factor vector for the active model version."""
        version, _wals, projector = self.ensure_loaded(session)
        existing_ids = set(
            session.scalars(select(BookFactor.book_id).where(BookFactor.model_version == version)).all()
        )
        all_books = self._fetch_book_dicts(session)
        missing = [b for b in all_books if b["book_id"] not in existing_ids]
        if missing:
            vecs = projector.project(missing)
            now = _utcnow()
            session.add_all(
                [
                    BookFactor(
                        book_id=item["book_id"],
                        model_version=version,
                        vector=[round(float(v), 6) for v in vecs[i]],
                        is_cold_start=True,
                        updated_at=now,
                    )
                    for i, item in enumerate(missing)
                ]
            )
            session.commit()
        return {
            "model_version": version,
            "projected_count": len(missing),
            "val_cosine_sim": projector.val_cosine_sim,
            "val_rmse": projector.val_rmse,
        }

    def _load_factor_matrix(
        self, session: Session, version: str
    ) -> tuple[list[str], np.ndarray, set[str]]:
        rows = session.scalars(
            select(BookFactor)
            .where(BookFactor.model_version == version)
            .order_by(BookFactor.book_id)
        ).all()
        book_ids = [r.book_id for r in rows]
        matrix = np.array([r.vector for r in rows], dtype=np.float64)
        cold_ids = {r.book_id for r in rows if r.is_cold_start}
        return book_ids, matrix, cold_ids

    def _get_recent_cumulative_exposure(
        self, session: Session, active_subjects: list[str], window_last_n: int = 100
    ) -> dict[str, float]:
        """Aggregate DCG-weighted exposure across recent online recommendation runs."""
        recent_runs = list(
            session.scalars(
                select(ModelRun.run_id)
                .where(ModelRun.algorithm == "rerank_online", ModelRun.status == "completed")
                .order_by(desc(ModelRun.started_at))
                .limit(window_last_n)
            ).all()
        )
        totals = {s: 0.0 for s in active_subjects}
        if not recent_runs:
            return totals
        rows = session.execute(
            select(Subject.code, func.coalesce(func.sum(RecommendationEvent.position_weight), 0.0))
            .join(Subject, RecommendationEvent.subject_id == Subject.id)
            .where(RecommendationEvent.run_id.in_(recent_runs))
            .group_by(Subject.code)
        ).all()
        for code, w in rows:
            if code in totals:
                totals[code] = float(w)
        return totals

    def recommend(
        self,
        session: Session,
        user_hash: str | None = None,
        patron_token: str | None = None,
        top_k: int = 10,
        mode: str = "rolling_budget",
        min_subject_share: float = 0.04,
        subject_floors: dict[str, float] | None = None,
        exclude_seen: bool = True,
        compare_unconstrained: bool = True,
        cold_start_boost: float = 0.05,
    ) -> dict[str, Any]:
        """Generate fairness-constrained top-K recommendations (F2) with full audit log."""
        resolved_hash = resolve_user_hash(user_hash, patron_token, self.settings.user_hash_salt)
        version, wals, _projector = self.ensure_loaded(session)

        subjects = list(session.scalars(select(Subject).order_by(Subject.code)).all())
        subj_codes = [s.code for s in subjects]
        subj_name_by_code = {s.code: s.name for s in subjects}
        subj_id_by_code = {s.code: s.id for s in subjects}
        subj_code_by_id = {s.id: s.code for s in subjects}

        # Resolve and validate fairness constraints strictly BEFORE solving (HTTP 422 on infeasible).
        min_shares = resolve_subject_min_shares(subj_codes, min_subject_share, subject_floors)

        all_books = {b.book_id: b for b in session.scalars(select(Book)).all()}
        factor_ids, factor_matrix, cold_ids = self._load_factor_matrix(session, version)
        if not factor_ids:
            raise ModelNotReadyError("book_factors table is empty for the active model version.")

        seen_ids: set[str] = set()
        if exclude_seen:
            seen_ids = set(
                session.scalars(
                    select(LoanAnon.book_id).where(LoanAnon.user_hash == resolved_hash)
                ).all()
            )

        user_scores = wals.score_user(resolved_hash)
        if user_scores is not None:
            user_state = "warm"
            u_idx = wals.user_to_idx[resolved_hash]
            all_scores = factor_matrix @ wals.user_factors[u_idx]
        else:
            # Cold-start patron fallback: smoothed popularity scaled inside [0, 1] + recency preference.
            user_state = "cold_start"
            pop_totals = np.asarray(wals.train_matrix_csr.sum(axis=0)).ravel().astype(np.float64)
            max_pop = float(np.max(pop_totals)) if pop_totals.size else 1.0
            warm_pop_map = {wals.item_ids[i]: float(pop_totals[i]) / max(max_pop, 1.0) for i in range(len(wals.item_ids))}
            all_scores = np.array(
                [warm_pop_map.get(b_id, 0.35 if b_id in cold_ids else 0.1) for b_id in factor_ids],
                dtype=np.float64,
            )

        candidates: list[CandidateItem] = []
        subject_available: dict[str, int] = {s: 0 for s in subj_codes}
        for i, b_id in enumerate(factor_ids):
            if b_id in seen_ids or b_id not in all_books:
                continue
            s_code = subj_code_by_id[all_books[b_id].subject_id]
            candidates.append(
                CandidateItem(
                    book_id=b_id,
                    subject_code=s_code,
                    raw_score=float(all_scores[i]),
                    is_cold_start=(b_id in cold_ids),
                )
            )
            subject_available[s_code] = subject_available.get(s_code, 0) + 1

        # Strict pre-check so even empty catalogues return structured HTTP 422 before creating a run.
        validate_exposure_constraints(
            min_shares=min_shares,
            subject_candidate_counts=subject_available,
            top_k=top_k,
            mode=mode,
        )

        pool = build_candidate_pool(candidates, top_overall=60, min_per_subject=5)
        unconstrained_ordered = sorted(candidates, key=lambda c: (-c.raw_score, c.book_id))
        unconstrained_rank_map = {c.book_id: r for r, c in enumerate(unconstrained_ordered, start=1)}

        cum_exposure = self._get_recent_cumulative_exposure(session, subj_codes) if mode == "rolling_budget" else None
        rerank_res = rerank_single_slate(
            candidates=pool,
            min_shares=min_shares,
            top_k=top_k,
            mode=mode,
            cumulative_exposure=cum_exposure,
            ensure_cold_boost=cold_start_boost,
        )

        # Persist audit trail ONLY after MILP succeeds.
        run_id = _new_run_id("rec")
        run_record = ModelRun(
            run_id=run_id,
            model_version=version,
            algorithm="rerank_online",
            hyperparams_json={"top_k": top_k, "mode": mode, "user_state": user_state},
            constraint_config_json={"min_subject_share": min_subject_share, "subject_floors": min_shares},
            status="completed",
            metrics_json={"solver_status": rerank_res.solver_status, "solver_ms": rerank_res.solver_ms},
            started_at=_utcnow(),
            finished_at=_utcnow(),
        )
        session.add(run_record)
        session.flush()

        rec_events: list[RecommendationEvent] = []
        items_out: list[dict[str, Any]] = []
        impressions_by_subj = {s: 0 for s in subj_codes}
        for rank_pos, (cand, pw) in enumerate(zip(rerank_res.selected, rerank_res.position_weights), start=1):
            book = all_books[cand.book_id]
            impressions_by_subj[cand.subject_code] += 1
            rec_events.append(
                RecommendationEvent(
                    run_id=run_id,
                    user_hash=resolved_hash,
                    book_id=cand.book_id,
                    subject_id=book.subject_id,
                    rank_pos=rank_pos,
                    raw_score=round(cand.raw_score, 6),
                    position_weight=pw,
                    is_cold_start=cand.is_cold_start,
                )
            )
            unc_rank = unconstrained_rank_map.get(cand.book_id, rank_pos)
            items_out.append(
                {
                    "rank": rank_pos,
                    "book_id": cand.book_id,
                    "title": book.title,
                    "author_anon": book.author_anon,
                    "subject_code": cand.subject_code,
                    "subject_name": subj_name_by_code[cand.subject_code],
                    "keywords": book.keywords,
                    "raw_score": round(cand.raw_score, 5),
                    "unconstrained_rank": unc_rank,
                    "rank_delta": unc_rank - rank_pos,
                    "position_weight": pw,
                    "is_cold_start": cand.is_cold_start,
                }
            )
        session.add_all(rec_events)

        slate_total_e = float(sum(rerank_res.position_weights))
        cum_after = {
            s: (cum_exposure.get(s, 0.0) if cum_exposure else 0.0) + rerank_res.subject_exposure.get(s, 0.0)
            for s in subj_codes
        }
        grand_after = float(sum(cum_after.values())) if mode == "rolling_budget" else slate_total_e

        exposure_rows: list[ExposureLog] = []
        exposure_summary: list[dict[str, Any]] = []
        for s in subj_codes:
            ew = rerank_res.subject_exposure.get(s, 0.0)
            share_val = (cum_after[s] / max(grand_after, 1e-12)) if mode == "rolling_budget" else (ew / max(slate_total_e, 1e-12))
            slate_share = ew / max(slate_total_e, 1e-12)
            req = min_shares[s]
            met = share_val >= req - 1e-6
            exposure_rows.append(
                ExposureLog(
                    run_id=run_id,
                    subject=s,
                    share=round(share_val, 6),
                    exposure_weight=round(ew, 6),
                    impression_count=impressions_by_subj[s],
                    min_required_share=round(req, 6),
                    constraint_met=met,
                )
            )
            exposure_summary.append(
                {
                    "subject_code": s,
                    "subject_name": subj_name_by_code[s],
                    "slate_impressions": impressions_by_subj[s],
                    "slate_share": round(slate_share, 4),
                    "tracked_share": round(share_val, 4),
                    "min_required_share": round(req, 4),
                    "constraint_met": met,
                }
            )
        session.add_all(exposure_rows)
        session.commit()

        unconstrained_out = None
        if compare_unconstrained:
            unconstrained_out = [
                {
                    "rank": r,
                    "book_id": c.book_id,
                    "title": all_books[c.book_id].title,
                    "subject_code": c.subject_code,
                    "subject_name": subj_name_by_code[c.subject_code],
                    "raw_score": round(c.raw_score, 5),
                    "is_cold_start": c.is_cold_start,
                }
                for r, c in enumerate(unconstrained_ordered[:top_k], start=1)
            ]

        return {
            "run_id": run_id,
            "model_version": version,
            "user_hash": resolved_hash,
            "user_state": user_state,
            "mode": mode,
            "solver_status": rerank_res.solver_status,
            "solver_ms": rerank_res.solver_ms,
            "constraint_met": rerank_res.constraint_met,
            "items": items_out,
            "unconstrained_items": unconstrained_out,
            "subject_exposure_summary": exposure_summary,
        }

    def run_tradeoff_analysis(
        self,
        session: Session,
        min_shares: list[float] | None = None,
        top_k: int = 10,
        eval_users: int = 250,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run F4 trade-off sweep and persist results to tradeoff_evaluations & artifacts/."""
        version, wals, _projector = self.ensure_loaded(session)
        factor_ids, factor_matrix, cold_ids = self._load_factor_matrix(session, version)
        books = list(session.scalars(select(Book)).all())
        subjects = list(session.scalars(select(Subject).order_by(Subject.code)).all())
        subj_code_by_id = {s.id: s.code for s in subjects}
        all_subjects = [s.code for s in subjects]
        item_subject_map = {b.book_id: subj_code_by_id[b.subject_id] for b in books}
        loan_shares = self._compute_subject_loan_shares(session)
        _train_loans, seen_train, _val_rel, test_rel = self._load_splits(session)

        result = run_tradeoff_sweep(
            wals_model=wals,
            all_book_ids=factor_ids,
            all_item_vectors=factor_matrix,
            item_subject_map=item_subject_map,
            cold_start_book_ids=cold_ids,
            all_subjects=all_subjects,
            loan_shares_by_subject=loan_shares,
            user_seen_train_ids=seen_train,
            user_test_relevant=test_rel,
            min_share_grid=min_shares,
            top_k=top_k,
            eval_users_limit=eval_users,
            seed=seed,
            artifacts_dir=self.artifacts_dir,
        )

        run_id = _new_run_id("eval")
        run_record = ModelRun(
            run_id=run_id,
            model_version=version,
            algorithm="tradeoff_sweep",
            hyperparams_json={"top_k": top_k, "eval_users": result["eval_users_count"], "seed": seed},
            constraint_config_json={"grid": [p["min_subject_share"] for p in result["points"]]},
            status="completed",
            metrics_json={"popularity_baseline": result["popularity_baseline"]},
            started_at=_utcnow(),
            finished_at=_utcnow(),
        )
        session.add(run_record)
        session.flush()

        for pt in result["points"]:
            session.add(
                TradeoffEvaluation(
                    run_id=run_id,
                    constraint_label=pt["constraint_label"],
                    min_subject_share=pt["min_subject_share"],
                    recall_at_10=pt["recall_at_10"],
                    ndcg_at_10=pt["ndcg_at_10"],
                    popularity_recall_at_10=pt["popularity_recall_at_10"],
                    subject_coverage=pt["subject_coverage"],
                    item_coverage=pt["item_coverage"],
                    gini_exposure=pt["gini_exposure"],
                    min_observed_share=pt["min_observed_share"],
                    feasible=pt["feasible"],
                    avg_solver_ms=pt["avg_solver_ms"],
                )
            )

        # Log reference constrained point exposure rows to exposure_log for auditability.
        ref_point = next(
            (p for p in result["points"] if p["feasible"] and abs(p["min_subject_share"] - result["reference_floor"]) < 1e-6),
            None,
        )
        if ref_point is None:
            ref_point = next((p for p in result["points"] if p["feasible"]), None)
        if ref_point and ref_point.get("subject_shares"):
            for s in all_subjects:
                sh = float(ref_point["subject_shares"].get(s, 0.0))
                req = float(ref_point["min_subject_share"])
                session.add(
                    ExposureLog(
                        run_id=run_id,
                        subject=s,
                        share=round(sh, 6),
                        exposure_weight=round(sh * result["eval_users_count"] * top_k, 4),
                        impression_count=0,
                        min_required_share=round(req, 6),
                        constraint_met=sh >= req - 1e-6,
                    )
                )
        session.commit()

        result["run_id"] = run_id
        result["model_version"] = version
        return result

    def get_exposure_snapshot(
        self, session: Session, run_id: str | None = None, window_last_n: int = 100
    ) -> dict[str, Any]:
        """Return persisted exposure_log rows and Gini inequality."""
        if run_id:
            run = session.get(ModelRun, run_id)
            if not run:
                raise ResourceNotFoundError(f"Unknown run_id '{run_id}'.")
            rows = list(
                session.scalars(
                    select(ExposureLog).where(ExposureLog.run_id == run_id).order_by(ExposureLog.subject)
                ).all()
            )
            shares = [r.share for r in rows]
            return {
                "scope": "run",
                "run_id": run_id,
                "gini_exposure": round(gini_coefficient(shares), 6),
                "rows": [
                    {
                        "subject": r.subject,
                        "share": r.share,
                        "exposure_weight": r.exposure_weight,
                        "impression_count": r.impression_count,
                        "min_required_share": r.min_required_share,
                        "constraint_met": r.constraint_met,
                    }
                    for r in rows
                ],
            }

        subjects = list(session.scalars(select(Subject).order_by(Subject.code)).all())
        subj_codes = [s.code for s in subjects]
        cum = self._get_recent_cumulative_exposure(session, subj_codes, window_last_n=window_last_n)
        total = float(sum(cum.values()))
        rows_out = [
            {
                "subject": s.code,
                "share": round(cum[s.code] / max(total, 1e-12), 6) if total > 0 else 0.0,
                "exposure_weight": round(cum[s.code], 6),
                "impression_count": 0,
                "min_required_share": s.default_min_share,
                "constraint_met": (cum[s.code] / max(total, 1e-12) >= s.default_min_share - 1e-6) if total > 0 else False,
            }
            for s in subjects
        ]
        return {
            "scope": f"rolling_last_{window_last_n}_online_runs",
            "run_id": None,
            "total_exposure_weight": round(total, 4),
            "gini_exposure": round(gini_coefficient([r["share"] for r in rows_out]), 6),
            "rows": rows_out,
        }
