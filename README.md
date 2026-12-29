# Recommender System with Fairness Constraints for Library Resources — Project 06.2

**Intern:** Nemat Ullah (Intern 06 — AI / Machine Learning, Semester 7, COMSATS Abbottabad)  
**Program:** M-Tech Production & Marketing — Training + Internship Program 2026, Batch 2  
**Brief Reference:** `M-Tech_Intern_Projects_Book_FINAL.pdf` (v1.0, pp. 47–48)

An implicit-feedback library recommender combining **weighted Alternating Least Squares (`implicit` wALS)**, **exact HiGHS MILP exposure-constrained re-ranking (`scipy.optimize.milp`)**, **content-based cold-start projection (TF-IDF + CV-tuned Ridge)**, and **accuracy-vs-coverage/Gini trade-off analysis**, served with a **FastAPI REST API**, **PostgreSQL 16 (Alembic)** schema, and **offline-ready editorial web portal**.

---

## Implemented Brief Functions (F1–F4)

| ID | Function | Implementation |
| --- | --- | --- |
| **F1** | Implicit matrix factorisation | `src/models/als_trainer.py` — `implicit` wALS with repeat-loan confidence scaling (`1 + α·r` or `1 + α·ln(1+r)`) + `PopularityBaseline` |
| **F2** | Exposure-constrained re-ranking | `src/reranker/milp_reranker.py` — dual-mode exact HiGHS binary assignment MILP (`per_slate` & `rolling_budget` for 12 subjects / `top_k=10`) + strict HTTP `422` infeasibility guard |
| **F3** | Cold start with content | `src/models/cold_start.py` — TF-IDF (1–2 n-grams) + one-hot subject → CV-tuned multi-output Ridge with `p10` warm-norm matching (`ADR-011`) |
| **F4** | Trade-off analysis | `src/evaluation/tradeoff.py`, `metrics.py`, `plots.py` — `Recall@10`, `NDCG@10`, popularity baseline, subject/item coverage, Gini inequality, min observed share, solver latency, PNG/CSV/JSON export |

---

## Quick Start

### ⚠️ Docker Compose path — NOT YET VERIFIED

> **Status (2026-12-29): `docker compose up --build` has NEVER been executed end-to-end.** The Docker Desktop / WSL2 stack could not be installed on the development PC used for this build (`Virtualization Enabled In Firmware: No`, non-elevated shell, reboot required). The `Dockerfile` and `docker-compose.yml` below are **statically reviewed only** — they are plausible but unproven. **Do not treat the Compose route as the verified entry point until someone runs it on a Docker-enabled machine and confirms the steps below.** Until then, use the verified local (non-Docker) route in the next section, which has been executed end-to-end (tests, bootstrap, live API, and the clean-extract ZIP check all pass).

The Compose stack, once executed on a Docker-enabled host, is started with two commands:

```bash
cp .env.example .env
docker compose up --build
```

Expected behaviour (to be confirmed on first real execution):
1. `db` (`postgres:16-alpine`) starts and passes `pg_isready` healthcheck.
2. `api` waits for `db` healthy, runs `python scripts/bootstrap.py` (Alembic migration → idempotent synthetic seed → F1/F3 train → F4 trade-off sweep), and serves:
   - **Web Portal:** `http://localhost:8000`
   - **OpenAPI / Swagger Docs:** `http://localhost:8000/docs`
   - **Health Check:** `http://localhost:8000/api/v1/health`
3. The `api` container reports its own `HEALTHCHECK` status via `GET /api/v1/health`.

> If the Compose route fails on first execution, treat that as the expected state, fix the breakage, and re-run — **do not mark `v1.0` frozen until this route is genuinely verified.**

---

## Local Non-Docker Setup & Run — ✅ VERIFIED Route (executed end-to-end: tests, bootstrap, live API, clean-ZIP extract)

```powershell
# 1. Create isolated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies (including dev/test tools)
pip install -r requirements-dev.txt

# 3. Configure local SQLite parity URL (PostgreSQL also supported via DATABASE_URL)
$env:DATABASE_URL = "sqlite:///./data/library_fair_rec.db"
$env:USER_HASH_SALT = "change-me-local-dev-salt"

# 4. Run idempotent bootstrap (migrate -> seed -> train -> F4 sweep)
python scripts/bootstrap.py

# 5. Start API + offline web portal
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser (Chart.js is self-hosted in `src/web/vendor/chart.umd.min.js` — no internet required).

---

## Environment Variables

See [`.env.example`](.env.example). No real secrets are committed anywhere in code or Git history.

| Variable | Purpose | Safe Dev Default |
| --- | --- | --- |
| `APP_ENV` | Runtime mode (`development` / `production` / `test`) | `development` |
| `APP_PORT` | Exposed HTTP port in Compose | `8000` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | PostgreSQL container credentials | `library_fair_rec` / `librec_user` / `changeme` (override in `.env`) |
| `DATABASE_URL` | SQLAlchemy 2.x URL (PostgreSQL primary; SQLite supported locally) | `sqlite:///./data/library_fair_rec.db` |
| `USER_HASH_SALT` | Secret salt for keyed HMAC-SHA256 `user_hash` pseudonymisation | `dev-salt` (override with random value in `.env`) |
| `SYNTHETIC_DATA_DIR` | Directory containing synthetic CSVs | `data/synthetic` |
| `ARTIFACTS_DIR` | Output folder for model snapshots & trade-off PNG/CSV/JSON | `artifacts` |
| `AUTO_BOOTSTRAP` | Auto-run `bootstrap.py` inside FastAPI lifespan | `false` (Compose runs it in container `CMD`) |
| `RANDOM_SEED` | Deterministic seed for corpus, wALS, Ridge & sweep | `42` |

---

## Running Tests & Standalone Evaluation

```powershell
# Full unit + integration test suite with coverage (verified locally: 29 passed, 96% coverage)
.\.venv\Scripts\python.exe -m pytest -v --cov=src --cov-report=term-missing

# Full 2,500-patron synthetic corpus + 250-user F4 trade-off sweep
.\.venv\Scripts\python.exe scripts\generate_synthetic_data.py --seed 42 --users 2500 --out data\synthetic
.\.venv\Scripts\python.exe scripts\run_evaluation.py --eval-users 250 --top-k 10 --seed 42
```

### Measured Snapshot (`seed=42`, verified locally)

- **Full-corpus warm+cold evaluation (`2,500` users):** wALS `test Recall@10 = 0.2241` vs. Popularity `0.1511` (`+48.3%`); `test NDCG@10 = 0.1658` vs. `0.1032`; F3 cold-start Ridge `val cosine = 0.4616`, `RMSE = 0.0189` (`alpha=10.0`).
- **250-user F4 trade-off sweep (`top_k=10`):**
  - Popularity baseline: `Recall@10 = 0.1530`, `Subject Coverage = 58.3%` (5 small subjects get `0%`), `Gini = 0.6290`.
  - Unconstrained wALS (`0.0%` floor): `Recall@10 = 0.2292`, `Gini = 0.3953`, `Min Obs Share = 1.91%`, `108` cold-start impressions.
  - Balanced MILP (`4.0%` floor): `Recall@10 = 0.2209`, `Gini = 0.2898` (`-26.7%`), `Min Obs Share = 4.01%`, `17.4 ms` avg solve.
  - Near-uniform (`8.3%` floor): `Gini = 0.0023`, `Min Obs Share = 8.30%`, `Recall@10 = 0.0607` (demonstrates sharp accuracy cliff).
  - Infeasible (`10.0%` × 12 = `120%`): flagged `feasible=false`; live API rejects `15%` (`180%`) with **HTTP `422 INFEASIBLE_EXPOSURE_CONSTRAINT`**.

---

## Packaging & Clean-ZIP Check

```powershell
python scripts/package_zip.py --ref v1.0 --out dist/06.2-library-fair-recommender-v1.0.zip
```

Verifies ZIP is strictly `< 500 MB`, built from the tagged Git commit (`git archive`), and contains zero `.venv/`, `node_modules/`, `__pycache__/`, `.pytest_cache/`, `.git/`, or `.env` files.

---

## Security & Operational Notes

- **No authentication or rate limiting.** This is an internal demo/evaluation service: `POST /api/v1/train`, `POST /api/v1/evaluation/tradeoff`, and `POST /api/v1/books` are unauthenticated and unthrottled, so any peer that can reach the port can trigger heavy training/sweep compute. Do **not** expose the service to untrusted networks without adding auth (e.g. a reverse proxy with authentication) — the brief explicitly scopes SSO/auth integrations out of this project.
- **Secrets.** No real secrets are committed. `POSTGRES_PASSWORD` and `USER_HASH_SALT` defaults in `.env.example` (`changeme`, `dev-salt`) are dev-only placeholders; override both in `.env` for any real deployment. Rotating `USER_HASH_SALT` breaks cross-deployment linkability of `user_hash` values (by design).
- **Determinism.** Set `OPENBLAS_NUM_THREADS=1` (already set in the `Dockerfile`) before running bootstrap/evaluation, otherwise OpenBLAS thread counts can shift wALS numerics slightly and the exported metrics will drift from the committed `artifacts/` snapshots.

## Privacy, Ethics & AI Disclosure

- **100% synthetic data:** Zero real student, library, or campus records.
- **Pseudonymisation:** Patron tokens are converted immediately to 64-char keyed HMAC-SHA256 digests (`loans_anon.user_hash`); no PII tables exist.
- **AI disclosure:** Full component-level disclosure is recorded in [`docs/tech_doc/ai_disclosure.md`](docs/tech_doc/ai_disclosure.md) and Section 12 of `docs/tech_doc/Project_06.2_Technical_Document.pdf`.
- **Publishing hold:** GitHub repository push and LinkedIn post remain on **HOLD** pending Nemat Ullah's explicit approval.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `HTTP 503 MODEL_NOT_READY` on `/recommendations` | Run `python scripts/bootstrap.py` or `POST /api/v1/train` first. |
| `HTTP 422 INFEASIBLE_EXPOSURE_CONSTRAINT` | Sum of requested subject shares exceeds `100%`, or `per_slate` mode was asked to fit > `top_k` constrained subjects. Use `mode="rolling_budget"` or lower the floor (`<= 8.3%` for 12 subjects). |
| `OpenBLAS is configured to use 12 threads` warning | Benign warning from `implicit`; set `OPENBLAS_NUM_THREADS=1` in your shell to silence it (already set in `Dockerfile`). |
| `docker compose` fails to start on Windows | Enable BIOS virtualization (`SVM Mode`), ensure WSL2 is installed with Admin privileges, and reboot. |
| Port `8000` already in use | Override `APP_PORT=8001` in `.env` (or `--port 8001` for `uvicorn`). |
| Missing `data/synthetic/*.csv` | Run `python scripts/generate_synthetic_data.py --seed 42 --users 2500 --out data/synthetic`. |

## Key Docs

- Planning (Stage 1–2): [`docs/planning/`](docs/planning/)
- Technical Document PDF (14 pages): [`docs/tech_doc/Project_06.2_Technical_Document.pdf`](docs/tech_doc/Project_06.2_Technical_Document.pdf)
- Demo Video Script (5–8 min, F1→F4 + 422 failure case): [`docs/demo_video_script.md`](docs/demo_video_script.md)
- AI Disclosure: [`docs/tech_doc/ai_disclosure.md`](docs/tech_doc/ai_disclosure.md)
