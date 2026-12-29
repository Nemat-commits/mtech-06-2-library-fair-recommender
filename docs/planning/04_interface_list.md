# Interface List — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Stage:** Stage 2 (Design Before Code) | **Date:** 2026-12-29

---

## 1. REST API Endpoints (FastAPI, OpenAPI at `/docs`)

Base prefix: `/api/v1` (all JSON; strict Pydantic v2 validation; standardized error envelope `{ "error_code": string, "message": string, "details": object }`).

| Method | Path | Brief Link | Request Payload / Query Params | Success Response | Error Cases |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Ops | — | `200`: `{status, db_connected, model_version, books_count, cold_start_count, loans_count}` | `503` if DB unreachable |
| `GET` | `/api/v1/subjects` | F2, F3 | — | `200`: list of subjects with `code`, `name`, `department_tier`, `book_count`, `loan_share`, `default_min_share` | — |
| `GET` | `/api/v1/books` | F3, UI | `?subject_code=&cold_start_only=&q=&limit=20&offset=0` | `200`: paginated catalogue items with `is_cold_start`, `has_factor_vector` | `400` bad pagination |
| `POST` | `/api/v1/books` | **F3** | `{book_id?, title, author_anon, subject_code, keywords, description?, publication_year?}` | `201`: created book + `projected_factor_dim`, `is_cold_start: true`, `cold_start_model_version` | `404` unknown subject; `409` duplicate `book_id`; `422` validation |
| `POST` | `/api/v1/books/project-cold-start` | **F3** | `{model_version?}` | `200`: count of newly projected cold-start books, `val_cosine_sim`, `val_rmse` | `503` if no warm model trained yet |
| `POST` | `/api/v1/train` | **F1, F3** | `{factors=32, regularization=0.05, alpha=20.0, iterations=20, seed=42}` | `200`: `{run_id, model_version, train_loans, warm_books, cold_books_projected, train_recall_at_10, val_recall_at_10, popularity_recall_at_10, duration_s}` | `422` invalid hyperparams; `409` empty `loans_anon` |
| `GET` | `/api/v1/models/latest` | F1, F3 | — | `200`: latest completed `model_runs` row + `cold_start_models` metrics | `404` if untrained |
| `POST` | `/api/v1/recommendations` | **F1, F2, F3** | `{user_hash? | patron_token?, top_k=10, mode="rolling_budget"|"per_slate", min_subject_share=0.04, subject_floors?: {code: float}, exclude_seen=true, compare_unconstrained=true}` | `200`: `{run_id, user_state, solver_status, solver_ms, constraint_met, items: [{rank, book_id, title, subject, raw_score, unconstrained_rank, rank_delta, position_weight, is_cold_start}], unconstrained_items?: [...], subject_exposure_summary: [...]}` | **`422` infeasible fairness constraint** (e.g. `sum(min_shares) > 1.0`, or `per_slate` integer sum `> top_k`, or subject with zero books); `503` if untrained |
| `GET` | `/api/v1/exposure` | **F2** | `?run_id=&window_last_n=100` | `200`: subject exposure rows from `exposure_log` (`subject`, `share`, `exposure_weight`, `impression_count`, `min_required_share`, `constraint_met`) + Gini coefficient | `404` unknown `run_id` |
| `POST` | `/api/v1/evaluation/tradeoff` | **F4** | `{min_shares?: [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.083, 0.10], top_k=10, eval_users=250, seed=42}` | `200`: `{run_id, points: [...], popularity_baseline: {recall_at_10, ndcg_at_10, subject_coverage, gini_exposure}, infeasible_points: [...], artifacts: {plot_png, csv_path, json_path}}` | `422` invalid grid; `503` if untrained |
| `GET` | `/api/v1/evaluation/tradeoff/latest` | **F4** | — | `200`: latest trade-off sweep points + baseline metrics + artifact download URLs | `404` if not yet evaluated |
| `GET` | `/api/v1/evaluation/artifacts/{filename}` | F4 | Path param (`tradeoff_curve.png`, `tradeoff_results.csv`, `tradeoff_results.json`) | `200`: file download (allowlisted filenames only — zero path traversal) | `404` / `400` invalid name |

### Example Error Envelope (Demo Failure Case — Infeasible Constraint)

```json
{
  "error_code": "INFEASIBLE_EXPOSURE_CONSTRAINT",
  "message": "Requested minimum exposure shares sum to 1.800, exceeding 1.000 across 12 active subjects.",
  "details": {
    "active_subject_count": 12,
    "requested_min_subject_share": 0.15,
    "total_required_share": 1.8,
    "max_feasible_uniform_share": 0.0833
  }
}
```

---

## 2. Web UI Screens (Served Directly by FastAPI at `/`)

Single responsive web console with four clean navigation tabs matching F1–F4 in brief order (zero `node_modules` bloat; semantic accessible HTML + clean editorial CSS + Chart.js):

| Screen / Tab | Users | Displayed Elements & Interactive Controls | Brief Mapping |
| --- | --- | --- | --- |
| **1. Overview & Model Status** | All | Health badges (DB, model version, warm vs. cold books, total anonymised loans), subject loan-share skew bar chart (showing popularity bias before re-ranking), **"Retrain wALS"** button with hyperparam controls & live Recall@10 vs. popularity baseline readout | **F1** + Privacy notice |
| **2. Recommendations & Fairness Comparator** | Students / Librarians | Patron selector (pre-seeded anonymised sample hashes + cold-start patron option), `top_k`, mode toggle (`rolling_budget` / `per_slate`), `min_subject_share` slider (intentionally allows testing > `0.083` to show live HTTP `422` handling!), **side-by-side Unconstrained ALS vs. MILP Fair Re-Ranked list** showing rank delta, `NEW` cold-start badge, solver status, latency (ms), and per-subject exposure table | **F2** (+ live **Failure Case**) |
| **3. Catalogue & Cold-Start Ingestion** | Librarians | Searchable book table filterable by subject & cold-start status; **"Add New Book"** form (title, anon author, subject, keywords, description) that immediately runs F3 projection and shows confirmation + nearest warm neighbors in latent space | **F3** |
| **4. Trade-Off Analytics & Export** | Librarians / Evaluators | **"Run Sweep"** trigger; interactive dual plots — (a) **Recall@10 & NDCG@10 vs. Subject Coverage / Gini** (with horizontal dashed Popularity Baseline), (b) **Min-Subject Exposure Share vs. Constraint Floor** (highlighting infeasible region); tabular sweep readout; download buttons for PNG / CSV / JSON | **F4** |

---

## 3. CLI / Script Interfaces (`scripts/`)

| Script | Purpose | Example Usage |
| --- | --- | --- |
| `scripts/generate_synthetic_data.py` | Deterministically generates skewed university library corpus (`subjects`, `books`, `loans_anon` with temporal train/val/test split) | `python scripts/generate_synthetic_data.py --seed 42 --out data/synthetic` |
| `scripts/bootstrap.py` | Idempotent container/local startup: Alembic migrate → seed if empty → train F1/F3 if missing → run initial F4 sweep | `python scripts/bootstrap.py` |
| `scripts/run_evaluation.py` | Runs full offline benchmark (F1 wALS vs. popularity, F2 cohort guarantee check, F3 pseudo-cold-start eval, F4 trade-off sweep) and exports plots/CSV/JSON | `python scripts/run_evaluation.py --output artifacts/` |
| `scripts/package_zip.py` | Builds clean `v1.0` ZIP from `git archive`, checks size < 500 MB, asserts zero forbidden paths (`.venv`, `.env`, caches) | `python scripts/package_zip.py --tag v1.0` |
