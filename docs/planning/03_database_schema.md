# Database Schema — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Stage:** Stage 2 (Design Before Code) | **Date:** 2026-12-29 | **Target Engine:** PostgreSQL 16 (via SQLAlchemy 2.x + Alembic; SQLite-compatible types for local unit tests)

---

## 1. Brief Column Compliance Check

All three tables mandated by Brief Section 6 (p. 47) are preserved **with exact table names and exact column names**:

| Brief Table | Brief Required Columns | Preserved? | Additional Columns Justification |
| --- | --- | --- | --- |
| `loans_anon` | `user_hash`, `book_id`, `count`, `last_loan` | Yes (exact) | `split` (`train`/`val`/`test`) for deterministic, leakage-free temporal evaluation |
| `book_factors` | `book_id`, `vector` | Yes (exact) | `model_version`, `is_cold_start`, `updated_at` for model versioning & cold-start auditing |
| `exposure_log` | `run_id`, `subject`, `share` | Yes (exact) | `id`, `exposure_weight`, `impression_count`, `min_required_share`, `constraint_met`, `created_at` for audit proof |

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    SUBJECTS ||--o{ BOOKS : classifies
    BOOKS ||--o{ LOANS_ANON : borrowed_in
    BOOKS ||--o{ BOOK_FACTORS : represented_by
    MODEL_RUNS ||--o{ BOOK_FACTORS : produces
    MODEL_RUNS ||--o{ COLD_START_MODELS : pairs_with
    MODEL_RUNS ||--o{ RECOMMENDATION_EVENTS : serves
    MODEL_RUNS ||--o{ EXPOSURE_LOG : logs
    MODEL_RUNS ||--o{ TRADEOFF_EVALUATIONS : evaluates
    BOOKS ||--o{ RECOMMENDATION_EVENTS : recommended_in
    SUBJECTS ||--o{ RECOMMENDATION_EVENTS : tagged_with

    SUBJECTS {
        int id PK
        varchar code UK
        varchar name
        varchar department_tier
        float default_min_share
    }
    BOOKS {
        varchar book_id PK
        varchar title
        varchar author_anon
        int subject_id FK
        text keywords
        text description
        int publication_year
        boolean is_new_arrival
        timestamp created_at
    }
    LOANS_ANON {
        varchar user_hash PK
        varchar book_id PK
        int count
        timestamp last_loan
        varchar split
    }
    MODEL_RUNS {
        varchar run_id PK
        varchar model_version
        varchar algorithm
        json hyperparams_json
        json constraint_config_json
        varchar status
        json metrics_json
        timestamp started_at
        timestamp finished_at
    }
    BOOK_FACTORS {
        varchar book_id PK
        varchar model_version PK
        json vector
        boolean is_cold_start
        timestamp updated_at
    }
    COLD_START_MODELS {
        int id PK
        varchar model_version UK
        varchar feature_pipeline
        float ridge_alpha
        float val_cosine_sim
        float val_rmse
        varchar artifact_path
        timestamp created_at
    }
    RECOMMENDATION_EVENTS {
        bigint id PK
        varchar run_id FK
        varchar user_hash
        varchar book_id FK
        int subject_id FK
        int rank_pos
        float raw_score
        float position_weight
        boolean is_cold_start
        timestamp created_at
    }
    EXPOSURE_LOG {
        bigint id PK
        varchar run_id FK
        varchar subject
        float share
        float exposure_weight
        int impression_count
        float min_required_share
        boolean constraint_met
        timestamp created_at
    }
    TRADEOFF_EVALUATIONS {
        bigint id PK
        varchar run_id FK
        varchar constraint_label
        float min_subject_share
        float recall_at_10
        float ndcg_at_10
        float popularity_recall_at_10
        float subject_coverage
        float item_coverage
        float gini_exposure
        float min_observed_share
        boolean feasible
        float avg_solver_ms
        timestamp created_at
    }
```

---

## 3. Planned Logical DDL (PostgreSQL 16 Reference)

> Design specification only — implemented via SQLAlchemy models + Alembic migration following Stage 2 review.

```sql
CREATE TABLE subjects (
    id                SERIAL PRIMARY KEY,
    code              VARCHAR(24) NOT NULL UNIQUE,
    name              VARCHAR(120) NOT NULL UNIQUE,
    department_tier   VARCHAR(16) NOT NULL CHECK (department_tier IN ('large', 'medium', 'small')),
    default_min_share DOUBLE PRECISION NOT NULL CHECK (default_min_share >= 0.0 AND default_min_share <= 1.0)
);

CREATE TABLE books (
    book_id          VARCHAR(32) PRIMARY KEY,
    title            VARCHAR(255) NOT NULL,
    author_anon      VARCHAR(120) NOT NULL,
    subject_id       INTEGER NOT NULL REFERENCES subjects(id) ON DELETE RESTRICT,
    keywords         TEXT NOT NULL DEFAULT '',
    description      TEXT NOT NULL DEFAULT '',
    publication_year INTEGER CHECK (publication_year BETWEEN 1800 AND 2030),
    is_new_arrival   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_books_subject_id ON books(subject_id);
CREATE INDEX idx_books_new_arrival ON books(is_new_arrival);

-- Brief Table 1 (exact columns: user_hash, book_id, count, last_loan)
CREATE TABLE loans_anon (
    user_hash  CHAR(64) NOT NULL,  -- HMAC-SHA256 hex digest (zero PII)
    book_id    VARCHAR(32) NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    count      INTEGER NOT NULL CHECK (count >= 1),
    last_loan  TIMESTAMPTZ NOT NULL,
    split      VARCHAR(10) NOT NULL DEFAULT 'train' CHECK (split IN ('train', 'val', 'test')),
    PRIMARY KEY (user_hash, book_id)
);
CREATE INDEX idx_loans_anon_book_id ON loans_anon(book_id);
CREATE INDEX idx_loans_anon_last_loan ON loans_anon(last_loan);
CREATE INDEX idx_loans_anon_split ON loans_anon(split);

CREATE TABLE model_runs (
    run_id                 VARCHAR(40) PRIMARY KEY,
    model_version          VARCHAR(40) NOT NULL,
    algorithm              VARCHAR(40) NOT NULL,  -- 'wals', 'rerank_batch', 'rerank_online', 'tradeoff_sweep'
    hyperparams_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    constraint_config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status                 VARCHAR(20) NOT NULL CHECK (status IN ('running', 'completed', 'infeasible', 'failed')),
    metrics_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at            TIMESTAMPTZ
);
CREATE INDEX idx_model_runs_version ON model_runs(model_version);
CREATE INDEX idx_model_runs_status ON model_runs(status);

-- Brief Table 2 (exact columns: book_id, vector)
CREATE TABLE book_factors (
    book_id       VARCHAR(32) NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    model_version VARCHAR(40) NOT NULL,
    vector        JSONB NOT NULL,  -- list of k floats (e.g., k=32); portable across PostgreSQL & SQLite
    is_cold_start BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, model_version)
);
CREATE INDEX idx_book_factors_version_cold ON book_factors(model_version, is_cold_start);

CREATE TABLE cold_start_models (
    id               SERIAL PRIMARY KEY,
    model_version    VARCHAR(40) NOT NULL UNIQUE,
    feature_pipeline VARCHAR(80) NOT NULL,
    ridge_alpha      DOUBLE PRECISION NOT NULL CHECK (ridge_alpha > 0.0),
    val_cosine_sim   DOUBLE PRECISION NOT NULL,
    val_rmse         DOUBLE PRECISION NOT NULL,
    artifact_path    VARCHAR(255) NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE recommendation_events (
    id              BIGSERIAL PRIMARY KEY,
    run_id          VARCHAR(40) NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    user_hash       CHAR(64) NOT NULL,
    book_id         VARCHAR(32) NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    subject_id      INTEGER NOT NULL REFERENCES subjects(id) ON DELETE RESTRICT,
    rank_pos        INTEGER NOT NULL CHECK (rank_pos >= 1),
    raw_score       DOUBLE PRECISION NOT NULL,
    position_weight DOUBLE PRECISION NOT NULL CHECK (position_weight > 0.0),
    is_cold_start   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_rec_events_run_subject ON recommendation_events(run_id, subject_id);
CREATE INDEX idx_rec_events_user ON recommendation_events(user_hash);

-- Brief Table 3 (exact columns: run_id, subject, share)
CREATE TABLE exposure_log (
    id                 BIGSERIAL PRIMARY KEY,
    run_id             VARCHAR(40) NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    subject            VARCHAR(120) NOT NULL,
    share              DOUBLE PRECISION NOT NULL CHECK (share >= 0.0 AND share <= 1.0),
    exposure_weight    DOUBLE PRECISION NOT NULL CHECK (exposure_weight >= 0.0),
    impression_count   INTEGER NOT NULL CHECK (impression_count >= 0),
    min_required_share DOUBLE PRECISION NOT NULL CHECK (min_required_share >= 0.0 AND min_required_share <= 1.0),
    constraint_met     BOOLEAN NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, subject)
);
CREATE INDEX idx_exposure_log_run_id ON exposure_log(run_id);

CREATE TABLE tradeoff_evaluations (
    id                      BIGSERIAL PRIMARY KEY,
    run_id                  VARCHAR(40) NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    constraint_label        VARCHAR(64) NOT NULL,
    min_subject_share       DOUBLE PRECISION NOT NULL,
    recall_at_10            DOUBLE PRECISION,
    ndcg_at_10              DOUBLE PRECISION,
    popularity_recall_at_10 DOUBLE PRECISION,
    subject_coverage        DOUBLE PRECISION,
    item_coverage           DOUBLE PRECISION,
    gini_exposure           DOUBLE PRECISION,
    min_observed_share      DOUBLE PRECISION,
    feasible                BOOLEAN NOT NULL,
    avg_solver_ms           DOUBLE PRECISION,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_tradeoff_eval_run_id ON tradeoff_evaluations(run_id);
```

---

## 4. Privacy, Portability & Retention Notes

- **Zero PII Guarantee:** No `patrons` / `students` / `users` table exists. `user_hash` is a 64-char hex HMAC-SHA256 digest computed with `USER_HASH_SALT` from environment variables; `author_anon` uses synthetic placeholder names (`Author-001`, etc.) in the synthetic corpus.
- **No Unbounded Binary Blobs in DB:** Factor vectors have small dimension (`k = 32` floats ≈ ~350 bytes JSON); model pipeline pickles/artifacts live on disk under `artifacts/` with paths stored in `cold_start_models`.
- **PostgreSQL / SQLite Portability:** Using SQLAlchemy `JSON` (mapped to `JSONB` on PostgreSQL, `TEXT/JSON` on SQLite) keeps migrations and tests consistent without requiring `pgvector`.
- **Retention & Cleanup:** Evaluation and online recommendation logs link to `run_id`, allowing clean retention pruning by `started_at` without touching `loans_anon` or `books`.
