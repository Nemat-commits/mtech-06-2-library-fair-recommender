# Architecture — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Stage:** Stage 2 (Design Before Code) | **Date:** 2026-12-29 | **Brief Ref:** pp. 47–48

---

## 1. High-Level System Architecture

The system follows a clean four-layer modular monolith + background training job pattern, orchestrated as a single-command stack via Docker Compose (`db` + `api` with embedded server-served web portal).

```mermaid
flowchart TB
    subgraph Clients["Clients"]
        UI["Library Portal & Fairness Dashboard\n(HTML/CSS/JS + Chart.js, served by FastAPI)"]
        CLI["CLI Evaluation / Batch Scripts\n(scripts/*.py)"]
    end

    subgraph API["FastAPI Service (src/api)"]
        R_CAT["Catalogue & Cold-Start Routes\n/books, /subjects"]
        R_REC["Recommendation Routes\n/recommendations"]
        R_TRN["Training & Evaluation Routes\n/train, /evaluation/tradeoff"]
        R_AUD["Audit & Health Routes\n/exposure, /health"]
    end

    subgraph Core["Domain & ML Layers (src/)"]
        F1["F1: wALS Trainer\nsrc/models/als_trainer.py\n(implicit library, CSR confidence matrix)"]
        F3["F3: Cold-Start Projector\nsrc/models/cold_start.py\n(TF-IDF + Ridge regression -> k-dim latent space)"]
        F2["F2: Exposure-Constrained Re-Ranker\nsrc/reranker/milp_reranker.py\n(scipy.optimize.milp / HiGHS)"]
        F4["F4: Trade-Off Evaluator\nsrc/evaluation/metrics.py & tradeoff.py\n(Recall@10, NDCG@10, Coverage, Gini, Popularity baseline)"]
        PRIV["Privacy & Validation\nsrc/core/security.py\n(HMAC-SHA256 hashing, constraint feasibility guard)"]
    end

    subgraph Storage["Persistence Layer"]
        DB[("PostgreSQL 16\n(SQLAlchemy 2.x + Alembic)\nloans_anon, book_factors, exposure_log,\nbooks, subjects, model_runs,\nrecommendation_events, tradeoff_evaluations")]
        ART["Local Artifact Store (artifacts/)\nfactor snapshots, trade-off PNG/CSV/JSON"]
    end

    UI --> R_CAT & R_REC & R_TRN & R_AUD
    CLI --> F1 & F3 & F4
    R_CAT --> PRIV --> F3 --> DB
    R_REC --> PRIV --> F2 --> DB
    R_TRN --> F1 --> F3 --> DB
    R_TRN --> F4 --> F2
    F4 --> ART
    F1 --> ART
    R_AUD --> DB
```

---

## 2. Functional Requirement to Design Mapping

| Brief ID | Requirement | Module(s) | DB Tables Written / Read | API / UI Surface |
| --- | --- | --- | --- | --- |
| **F1** | Implicit matrix factorisation (wALS with confidence weights for repeat loans) | `src/models/als_trainer.py`, `src/models/popularity_baseline.py` | Read `loans_anon`, `books`; write `book_factors`, `model_runs` | `POST /api/v1/train`, `GET /api/v1/models/latest`; Admin Training Panel |
| **F2** | Exposure-constrained re-ranking via integer programme enforcing min exposure per subject | `src/reranker/milp_reranker.py`, `src/reranker/constraints.py` | Read `book_factors`, `books`, `subjects`, `exposure_log` (rolling budget); write `recommendation_events`, `exposure_log` | `POST /api/v1/recommendations`, `GET /api/v1/exposure`; Patron Portal & Exposure Monitor |
| **F3** | Cold start with content (project new books into latent space using subject & keyword features) | `src/models/cold_start.py` | Read `books`, `subjects`, `book_factors` (warm); write `book_factors` (`is_cold_start=true`), `cold_start_models` | `POST /api/v1/books`, `POST /api/v1/books/project-cold-start`; New Arrival Ingestion Form |
| **F4** | Trade-off analysis (ranking accuracy vs. subject coverage and Gini exposure across constraint strengths) | `src/evaluation/metrics.py`, `src/evaluation/tradeoff.py`, `src/evaluation/plots.py` | Read `loans_anon` (held-out split), `books`, `subjects`, `book_factors`; write `tradeoff_evaluations`, `exposure_log` | `POST /api/v1/evaluation/tradeoff`, `GET /api/v1/evaluation/tradeoff/latest`; Fairness Trade-Off Dashboard |

---

## 3. Core Request & Training Data Flows

### 3.1 Training & Bootstrap Flow (Idempotent One-Command Startup)

```mermaid
sequenceDiagram
    participant C as Docker Compose / Bootstrap
    participant DB as PostgreSQL 16
    participant GEN as Synthetic Generator
    participant F1 as wALS Trainer
    participant F3 as Cold-Start Projector
    participant F4 as Trade-Off Evaluator

    C->>DB: Wait for DB healthy + run Alembic migrations
    C->>DB: Check if subjects/books/loans_anon seeded
    alt Empty database
        C->>GEN: Generate deterministic corpus (12 subjects, 1,200 books, 2,500 users)
        GEN->>DB: Insert subjects, books (1,100 warm + 100 cold), loans_anon
    end
    C->>F1: Train wALS on temporal train split (confidence = 1 + alpha * count)
    F1->>DB: Persist warm book_factors + model_runs record
    F1->>F3: Fit TF-IDF + Ridge(alpha via CV) on warm books
    F3->>DB: Project 100 cold-start books into book_factors (is_cold_start=true)
    C->>F4: Run constraint sweep + popularity baseline on temporal test split
    F4->>DB: Store tradeoff_evaluations + exposure_log rows
    F4->>C: Export trade-off PNG/CSV/JSON under artifacts/
```

### 3.2 Online Recommendation Request Flow (F2)

1. Client calls `POST /api/v1/recommendations` with `user_hash` (or raw ephemeral session token hashed immediately server-side and discarded), `top_k` (default `10`), `mode` (`"per_slate"` or `"rolling_budget"`), and optional `min_subject_share` / per-subject overrides.
2. **Validation Guard:** Checks `sum(min_shares) <= 1.0`, every subject has candidate books available, and in `per_slate` mode checks `sum(ceil_slot_floors) <= top_k`. **If violated, immediately returns HTTP `422` with structured details — never silently drops constraints.**
3. **Candidate Generation:**
   - Warm user: dot product `u_hat · V^T` across warm AND projected cold-start books in `book_factors` (excluding already-loaned books if `exclude_seen=true`). Selects top `M` overall candidates PLUS top `r_s` candidates per subject so every subject is represented in the candidate pool `C` (prevents artificial candidate-pool infeasibility).
   - Cold-start user (no loan history): scores warm books by smoothed popularity (loan total normalised to `[0, 1]`); cold-start books receive a fixed popularity-scaled fallback score (`0.35` if projected, `0.1` otherwise), clearly flagged as `user_state: "cold_start"`. The score is a popularity proxy only — no collaborative signal exists for patrons with zero loan history.
4. **MILP Re-Ranking (HiGHS):** Solves position-weighted binary assignment MILP (`x_{i,r} ∈ {0, 1}`) maximizing relevance × DCG examination weight subject to subject exposure floors (or rolling-budget deficit floor adjusted against recent `exposure_log`).
5. **Audit Persistence:** Writes served items to `recommendation_events` and updates run-level subject exposure shares in `exposure_log`. Returns ranked recommendations with raw score, rank shift, subject, `is_cold_start` badge, constraint satisfaction proof, and solver status/latency.

---

## 4. Runtime Deployment Topology

- **Containerized Target (Brief Section 7):** `docker-compose.yml` defines two services on an isolated bridge network:
  - `db`: `postgres:16-alpine`, named volume `pgdata`, healthcheck via `pg_isready`, credentials injected strictly via `.env`.
  - `api`: Python 3.11-slim running Alembic migration → idempotent seed/train bootstrap (`scripts/bootstrap.py`) → `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`. Serves REST API (`/api/v1/*`), OpenAPI docs (`/docs`), and static web portal (`/`).
- **Single Documented Command (README):** `docker compose up --build` (after copying `.env.example` to `.env`, or using safe documented dev defaults with no real secrets).
- **Local Non-Docker Dev/Test Parity:** Because Docker/WSL2 is not currently installed on Nemat's Windows PC, `DATABASE_URL` accepts both `postgresql+psycopg://...` and `sqlite:///...` via SQLAlchemy 2.x. Local pytest unit/integration runs verify logic immediately, while real PostgreSQL + `docker compose up --build` verification **must** be executed on a Docker-enabled host before `v1.0` freeze.

---

## 5. Privacy, Security & Error-Handling Boundaries

- **Pseudonymisation:** No raw student IDs, names, or emails exist anywhere in the schema. `src/core/security.py` computes `HMAC-SHA256(USER_HASH_SALT, patron_token)`. Changing/rotating the salt invalidates linkability.
- **Aggregate Reporting Floor:** Aggregate subject loan summaries in the API suppress exact small-cohort slices if ever exposed per demographic (here only subject-level totals are shown, never individual patron borrowing histories outside keyed lookup).
- **Input Validation:** Strict Pydantic v2 bounds (`1 <= top_k <= 50`, `0.0 <= min_subject_share <= 1.0`, text length limits on cold-start book keywords, parameterized SQLAlchemy queries only — zero string-concatenated SQL).
- **Failure Handling (No Silent Degradation):**
  - Infeasible fairness constraints → HTTP `422 Unprocessable Entity` with exact offending sum/subjects.
  - Unknown subject on book ingestion → HTTP `404 Not Found`.
  - Empty candidate pool or missing trained model → HTTP `503 Service Unavailable` with remediation hint (`POST /api/v1/train`).
  - Unexpected solver failure → HTTP `500` with opaque correlation ID (no stack trace leaked to client).
  - Demo failure case: Requesting `min_subject_share = 0.15` across 12 subjects (`1.80 > 1.00`) triggers live `422` validation proof showing the constraint engine never silently ignores impossible fairness guarantees.
