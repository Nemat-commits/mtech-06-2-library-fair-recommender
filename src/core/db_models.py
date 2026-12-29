"""ORM schema matching 03_database_schema.md and Brief Section 6 exact columns."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.core.db import Base

# Maps to JSONB on PostgreSQL 16 and TEXT/JSON on SQLite.
JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Subject(Base):
    __tablename__ = "subjects"
    __table_args__ = (
        CheckConstraint("department_tier IN ('large', 'medium', 'small')", name="ck_subjects_tier"),
        CheckConstraint("default_min_share >= 0.0 AND default_min_share <= 1.0", name="ck_subjects_share"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(24), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    department_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    default_min_share: Mapped[float] = mapped_column(Float, nullable=False, default=0.04)

    books: Mapped[list[Book]] = relationship(back_populates="subject")


class Book(Base):
    __tablename__ = "books"
    __table_args__ = (
        Index("idx_books_subject_id", "subject_id"),
        Index("idx_books_new_arrival", "is_new_arrival"),
    )

    book_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    author_anon: Mapped[str] = mapped_column(String(120), nullable=False)
    subject_id: Mapped[int] = mapped_column(ForeignKey("subjects.id", ondelete="RESTRICT"), nullable=False)
    keywords: Mapped[str] = mapped_column(Text, nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_new_arrival: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    subject: Mapped[Subject] = relationship(back_populates="books")


class LoanAnon(Base):
    """Brief Table 1: loans_anon(user_hash, book_id, count, last_loan)."""

    __tablename__ = "loans_anon"
    __table_args__ = (
        CheckConstraint("count >= 1", name="ck_loans_count_pos"),
        CheckConstraint("split IN ('train', 'val', 'test')", name="ck_loans_split"),
        Index("idx_loans_anon_book_id", "book_id"),
        Index("idx_loans_anon_last_loan", "last_loan"),
        Index("idx_loans_anon_split", "split"),
    )

    user_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    book_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("books.book_id", ondelete="CASCADE"), primary_key=True
    )
    count: Mapped[int] = mapped_column(Integer, nullable=False)
    last_loan: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    split: Mapped[str] = mapped_column(String(10), nullable=False, default="train")


class ModelRun(Base):
    __tablename__ = "model_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'infeasible', 'failed')",
            name="ck_model_runs_status",
        ),
        Index("idx_model_runs_version", "model_version"),
        Index("idx_model_runs_status", "status"),
    )

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(40), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(40), nullable=False)
    hyperparams_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    constraint_config_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False, default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BookFactor(Base):
    """Brief Table 2: book_factors(book_id, vector)."""

    __tablename__ = "book_factors"
    __table_args__ = (Index("idx_book_factors_version_cold", "model_version", "is_cold_start"),)

    book_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("books.book_id", ondelete="CASCADE"), primary_key=True
    )
    model_version: Mapped[str] = mapped_column(String(40), primary_key=True)
    vector: Mapped[list[float]] = mapped_column(JSON_TYPE, nullable=False)
    is_cold_start: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ColdStartModel(Base):
    __tablename__ = "cold_start_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    feature_pipeline: Mapped[str] = mapped_column(String(80), nullable=False)
    ridge_alpha: Mapped[float] = mapped_column(Float, nullable=False)
    val_cosine_sim: Mapped[float] = mapped_column(Float, nullable=False)
    val_rmse: Mapped[float] = mapped_column(Float, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class RecommendationEvent(Base):
    __tablename__ = "recommendation_events"
    __table_args__ = (
        CheckConstraint("rank_pos >= 1", name="ck_rec_rank_pos"),
        CheckConstraint("position_weight > 0.0", name="ck_rec_pos_weight"),
        Index("idx_rec_events_run_subject", "run_id", "subject_id"),
        Index("idx_rec_events_user", "user_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(40), ForeignKey("model_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    user_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    book_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("books.book_id", ondelete="CASCADE"), nullable=False
    )
    subject_id: Mapped[int] = mapped_column(ForeignKey("subjects.id", ondelete="RESTRICT"), nullable=False)
    rank_pos: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_score: Mapped[float] = mapped_column(Float, nullable=False)
    position_weight: Mapped[float] = mapped_column(Float, nullable=False)
    is_cold_start: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ExposureLog(Base):
    """Brief Table 3: exposure_log(run_id, subject, share)."""

    __tablename__ = "exposure_log"
    __table_args__ = (
        UniqueConstraint("run_id", "subject", name="uq_exposure_run_subject"),
        CheckConstraint("share >= 0.0 AND share <= 1.0", name="ck_exposure_share"),
        CheckConstraint("exposure_weight >= 0.0", name="ck_exposure_weight"),
        CheckConstraint("impression_count >= 0", name="ck_exposure_count"),
        Index("idx_exposure_log_run_id", "run_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(40), ForeignKey("model_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    subject: Mapped[str] = mapped_column(String(120), nullable=False)
    share: Mapped[float] = mapped_column(Float, nullable=False)
    exposure_weight: Mapped[float] = mapped_column(Float, nullable=False)
    impression_count: Mapped[int] = mapped_column(Integer, nullable=False)
    min_required_share: Mapped[float] = mapped_column(Float, nullable=False)
    constraint_met: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class TradeoffEvaluation(Base):
    __tablename__ = "tradeoff_evaluations"
    __table_args__ = (Index("idx_tradeoff_eval_run_id", "run_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(40), ForeignKey("model_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    constraint_label: Mapped[str] = mapped_column(String(64), nullable=False)
    min_subject_share: Mapped[float] = mapped_column(Float, nullable=False)
    recall_at_10: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndcg_at_10: Mapped[float | None] = mapped_column(Float, nullable=True)
    popularity_recall_at_10: Mapped[float | None] = mapped_column(Float, nullable=True)
    subject_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    item_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    gini_exposure: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_observed_share: Mapped[float | None] = mapped_column(Float, nullable=True)
    feasible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    avg_solver_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
