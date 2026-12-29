"""Initial schema for Project 06.2 (PostgreSQL 16 + SQLite parity).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "subjects",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("code", sa.String(length=24), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("department_tier", sa.String(length=16), nullable=False),
        sa.Column("default_min_share", sa.Float(), nullable=False),
        sa.CheckConstraint("department_tier IN ('large', 'medium', 'small')", name="ck_subjects_tier"),
        sa.CheckConstraint("default_min_share >= 0.0 AND default_min_share <= 1.0", name="ck_subjects_share"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("code"),
        sa.UniqueConstraint("name"),
    )

    op.create_table(
        "books",
        sa.Column("book_id", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("author_anon", sa.String(length=120), nullable=False),
        sa.Column("subject_id", sa.Integer(), nullable=False),
        sa.Column("keywords", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("publication_year", sa.Integer(), nullable=True),
        sa.Column("is_new_arrival", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["subject_id"], ["subjects.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("book_id"),
    )
    op.create_index("idx_books_subject_id", "books", ["subject_id"])
    op.create_index("idx_books_new_arrival", "books", ["is_new_arrival"])

    op.create_table(
        "loans_anon",
        sa.Column("user_hash", sa.String(length=64), nullable=False),
        sa.Column("book_id", sa.String(length=32), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.Column("last_loan", sa.DateTime(timezone=True), nullable=False),
        sa.Column("split", sa.String(length=10), nullable=False),
        sa.CheckConstraint("count >= 1", name="ck_loans_count_pos"),
        sa.CheckConstraint("split IN ('train', 'val', 'test')", name="ck_loans_split"),
        sa.ForeignKeyConstraint(["book_id"], ["books.book_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_hash", "book_id"),
    )
    op.create_index("idx_loans_anon_book_id", "loans_anon", ["book_id"])
    op.create_index("idx_loans_anon_last_loan", "loans_anon", ["last_loan"])
    op.create_index("idx_loans_anon_split", "loans_anon", ["split"])

    op.create_table(
        "model_runs",
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("algorithm", sa.String(length=40), nullable=False),
        sa.Column("hyperparams_json", JSON_TYPE, nullable=False),
        sa.Column("constraint_config_json", JSON_TYPE, nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("metrics_json", JSON_TYPE, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'infeasible', 'failed')",
            name="ck_model_runs_status",
        ),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("idx_model_runs_version", "model_runs", ["model_version"])
    op.create_index("idx_model_runs_status", "model_runs", ["status"])

    op.create_table(
        "book_factors",
        sa.Column("book_id", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("vector", JSON_TYPE, nullable=False),
        sa.Column("is_cold_start", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["book_id"], ["books.book_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("book_id", "model_version"),
    )
    op.create_index("idx_book_factors_version_cold", "book_factors", ["model_version", "is_cold_start"])

    op.create_table(
        "cold_start_models",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("feature_pipeline", sa.String(length=80), nullable=False),
        sa.Column("ridge_alpha", sa.Float(), nullable=False),
        sa.Column("val_cosine_sim", sa.Float(), nullable=False),
        sa.Column("val_rmse", sa.Float(), nullable=False),
        sa.Column("artifact_path", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("model_version"),
    )

    op.create_table(
        "recommendation_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("user_hash", sa.String(length=64), nullable=False),
        sa.Column("book_id", sa.String(length=32), nullable=False),
        sa.Column("subject_id", sa.Integer(), nullable=False),
        sa.Column("rank_pos", sa.Integer(), nullable=False),
        sa.Column("raw_score", sa.Float(), nullable=False),
        sa.Column("position_weight", sa.Float(), nullable=False),
        sa.Column("is_cold_start", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("rank_pos >= 1", name="ck_rec_rank_pos"),
        sa.CheckConstraint("position_weight > 0.0", name="ck_rec_pos_weight"),
        sa.ForeignKeyConstraint(["book_id"], ["books.book_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.run_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["subject_id"], ["subjects.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_rec_events_run_subject", "recommendation_events", ["run_id", "subject_id"])
    op.create_index("idx_rec_events_user", "recommendation_events", ["user_hash"])

    op.create_table(
        "exposure_log",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("subject", sa.String(length=120), nullable=False),
        sa.Column("share", sa.Float(), nullable=False),
        sa.Column("exposure_weight", sa.Float(), nullable=False),
        sa.Column("impression_count", sa.Integer(), nullable=False),
        sa.Column("min_required_share", sa.Float(), nullable=False),
        sa.Column("constraint_met", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("share >= 0.0 AND share <= 1.0", name="ck_exposure_share"),
        sa.CheckConstraint("exposure_weight >= 0.0", name="ck_exposure_weight"),
        sa.CheckConstraint("impression_count >= 0", name="ck_exposure_count"),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", "subject", name="uq_exposure_run_subject"),
    )
    op.create_index("idx_exposure_log_run_id", "exposure_log", ["run_id"])

    op.create_table(
        "tradeoff_evaluations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("constraint_label", sa.String(length=64), nullable=False),
        sa.Column("min_subject_share", sa.Float(), nullable=False),
        sa.Column("recall_at_10", sa.Float(), nullable=True),
        sa.Column("ndcg_at_10", sa.Float(), nullable=True),
        sa.Column("popularity_recall_at_10", sa.Float(), nullable=True),
        sa.Column("subject_coverage", sa.Float(), nullable=True),
        sa.Column("item_coverage", sa.Float(), nullable=True),
        sa.Column("gini_exposure", sa.Float(), nullable=True),
        sa.Column("min_observed_share", sa.Float(), nullable=True),
        sa.Column("feasible", sa.Boolean(), nullable=False),
        sa.Column("avg_solver_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_tradeoff_eval_run_id", "tradeoff_evaluations", ["run_id"])


def downgrade() -> None:
    op.drop_table("tradeoff_evaluations")
    op.drop_table("exposure_log")
    op.drop_table("recommendation_events")
    op.drop_table("cold_start_models")
    op.drop_table("book_factors")
    op.drop_table("model_runs")
    op.drop_table("loans_anon")
    op.drop_table("books")
    op.drop_table("subjects")
