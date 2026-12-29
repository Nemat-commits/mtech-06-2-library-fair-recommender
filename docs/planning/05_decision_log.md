# Decision Log (ADRs) — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Stage:** Stage 2 (Design Before Code) | **Date:** 2026-12-29

Every major architectural, algorithmic, and tooling choice is recorded with options considered and rationale so Nemat can explain and defend each decision in Weeks 3, 5, and final oral review (Part 4 p. 6; Part 6 p. 9).

---

### ADR-001: Implicit Matrix Factorisation Engine (`implicit` wALS)
- **Options considered:** (a) `implicit.als.AlternatingLeastSquares` (Cython/OpenMP), (b) pure-NumPy closed-form wALS loop, (c) BPR / LightFM.
- **Decision:** Use **`implicit` library wALS** (exact match to Brief Section 7: "implicit library" + Section 4: "weighted alternating least squares"), with a small pure-NumPy reference check inside unit tests for mathematical sanity.
- **Reason:** Brief explicitly asks for wALS with confidence weights for repeat loans (`c_ui = 1 + alpha * r_ui`, Hu–Koren–Volinsky 2008). `implicit` runs in < 2 seconds on 1,200 books × 2,500 users on CPU. Note: will verify exact wheel install cleanly inside Docker Linux slim image AND on Windows Python 3.11.
- **Status:** Accepted.

### ADR-002: Integer Programming Solver (`scipy.optimize.milp` / HiGHS)
- **Options considered:** (a) `scipy.optimize.milp` backed by **HiGHS**, (b) `PuLP` backed by bundled `CBC`, (c) heuristic greedy round-robin re-ranking.
- **Decision:** **`scipy.optimize.milp` (HiGHS)** — Brief Section 7 explicitly permits "SciPy optimisation or PuLP".
- **Reason:** Already built into SciPy ≥ 1.9 (`scipy 1.17.1` installed locally), eliminates external solver binary path issues on Windows/Docker, solves 800-variable position-weighted MILPs in milliseconds, and provides exact primal/dual optimality status flags. Greedy heuristics were rejected because Brief F2 requires an **integer programme**.
- **Status:** Accepted.

### ADR-003: Dual-Mode Exposure Constraint Formulation (Feasibility with `|S| > K`)
- **Options considered:** (a) Single-user hard quota `>= 1` per subject only, (b) Global batch MILP over all `U` users simultaneously, (c) **Dual-mode**: exact position-weighted **Per-Slate Quota MILP** (when `sum(ceil floors) <= K`) AND **Rolling-Budget / Deficit-Aware Cohort MILP** (for `|S| = 12 > K = 10` and fractional target shares `p_min[s]`).
- **Decision:** Option (c) — Dual-mode MILP.
- **Reason:** With 12 subjects and `top_k = 10`, giving every subject ≥ 1 slot in a single slate is mathematically impossible (pigeonhole principle). Rolling-budget/cohort mode tracks cumulative DCG-weighted exposure `e_r = 1 / log2(r + 1)` in `exposure_log` and guarantees minimum exposure share across served batches while staying fast (< 50 ms per user request). Per-slate mode remains available for `K >= |S|` or grouped-subject floors.
- **Status:** Accepted.

### ADR-004: Strict Infeasibility Handling vs. Silent Fallback
- **Options considered:** (a) Silently clip/relax impossible constraints and return `200`, (b) Return explicit HTTP **`422 Unprocessable Entity`** with structured math diagnostics when requested shares are infeasible.
- **Decision:** Option (b).
- **Reason:** Silently dropping fairness constraints hides real bugs and misleads librarians. Returning `422` makes the constraint guarantee trustworthy and provides an honest, meaningful failure case for Section 16's demonstration requirement.
- **Status:** Accepted.

### ADR-005: Cold-Start Latent Space Projection (TF-IDF + Multi-Output Ridge)
- **Options considered:** (a) **TF-IDF (title + subject + keywords + description) + one-hot subject → Ridge regression** into wALS factor space, (b) Sentence-BERT dense embeddings → MLP projection, (c) Random/popularity fallback only.
- **Decision:** Option (a).
- **Reason:** Directly matches F3 ("using subject and keyword features"), deterministic, fast (< 1 s fit), explainable, zero large transformer weights (keeps ZIP tiny, < 25 MB), and evaluated rigorously via held-out pseudo-cold-start cosine similarity & RMSE.
- **Status:** Accepted.

### ADR-006: Vector Storage (`JSON`/`JSONB` in PostgreSQL 16 vs. `pgvector`)
- **Options considered:** (a) `pgvector` extension, (b) `JSONB` array in standard `postgres:16-alpine` (mapped to SQLAlchemy `JSON` for SQLite test parity).
- **Decision:** Option (b).
- **Reason:** With `1,200` books and `k = 32` dimensions, an in-memory NumPy matrix `(1200, 32)` float32 occupies ~150 KB and scores in < 0.2 ms. Installing `pgvector` adds container build complexity with zero performance benefit at this scale.
- **Status:** Accepted.

### ADR-007: Web UI Architecture (Server-Served HTML/CSS/JS + Chart.js vs. React SPA)
- **Options considered:** (a) React + Vite + Node container, (b) **Lightweight HTML/CSS/ES6 JS + Chart.js served directly from FastAPI**.
- **Decision:** Option (b) for `06.2` (note: `06.3` explicitly requires React in its brief, so React will be used there).
- **Reason:** Brief `06.2` Section 7 does not mandate React. Avoiding a Node build step and `node_modules` removes container failure modes during the M-Tech check, reduces RAM usage on 16 GB machines, and keeps the ZIP dramatically smaller and faster to boot.
- **Status:** Accepted. *(Self-host Chart.js static minified JS so the UI also works 100% offline inside an air-gapped M-Tech check!)*

### ADR-008: Dataset Strategy (Deterministic Skewed Synthetic Corpus + Optional Public Benchmark)
- **Options considered:** (a) Scrape real campus library logs (PROHIBITED without written permission + privacy risk), (b) Bundle raw third-party book datasets directly inside ZIP, (c) **Generate deterministic skewed synthetic university library corpus** (12 subjects in 3 funding tiers, 1,200 books incl. 100 cold-start, 2,500 hashed patrons, ~38k loans, temporal split) + optional documented script for public anonymised Goodbooks-10k/Book-Crossing benchmark.
- **Decision:** Option (c).
- **Reason:** Zero PII, reproducible via `--seed 42`, explicitly models the exact small-department under-exposure phenomenon in the brief, controls ground-truth cold-start arrivals, and stays < 5 MB inside the ZIP.
- **Status:** Accepted.

### ADR-009: Patron Pseudonymisation (Keyed HMAC-SHA256)
- **Options considered:** (a) Plain integer `user_id`, (b) Unsalted SHA-256, (c) **Keyed HMAC-SHA256 (`USER_HASH_SALT` env var)**.
- **Decision:** Option (c).
- **Reason:** Plain IDs or unsalted hashes of structured campus roll numbers are trivial to brute-force via rainbow tables. Keyed HMAC keeps `user_hash` deterministic inside a deployment while preventing offline reversal if the database dump leaks.
- **Status:** Accepted.

### ADR-010: Database Abstraction & Docker Verification Gap
- **Options considered:** (a) Hard-code `psycopg` PostgreSQL only, (b) **SQLAlchemy 2.x + Alembic supporting `postgresql+psycopg://` (primary, Docker Compose) and `sqlite:///` (local dev/unit-test convenience)**.
- **Decision:** Option (b), **with strict honesty rule**: PostgreSQL 16 via `docker compose up --build` remains the primary delivery runtime and **must be genuinely executed** once Docker Desktop/WSL2 (or a Docker host) is installed before freezing `v1.0`.
- **Status:** Accepted — *Action required: verify Docker availability before v1.0 freeze.*

### ADR-011: Cold-Start Norm Scaling (`p10` Warm Quantile vs. Mean Warm Norm)
- **Options considered:** (a) Raw unscaled Ridge output (RMSE `0.0181`, norms `0.039–0.061` → `0 / 2500` cold-start impressions on validation), (b) Mean warm-norm scaling (`0.1118` → over-inflated centroid vectors captured `1,440 / 2500` = `57.6%` of slots, dropping `Recall@10` below Popularity Baseline), (c) **Lower-decile (`p10`) warm-norm scaling (~`0.079`)**.
- **Decision:** Option (c) — label-free distributional `p10` warm-norm matching.
- **Reason:** Ridge-projected cold-start books sit near dense cluster centroids with smaller L2 norm than popular warm books. Scaling to the 10th percentile of warm norms places newly arrived books proportionally (~7% of impressions vs. 8.3% catalogue share) without displacing proven warm books, preserving strong `val_Recall@10` above the popularity baseline.
- **Status:** Accepted (validated experimentally 2026-12-29).
