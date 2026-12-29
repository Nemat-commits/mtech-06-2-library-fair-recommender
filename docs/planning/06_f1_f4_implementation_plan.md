# F1–F4 Implementation Plan — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Stage:** Stage 2 (Design Before Code) | **Date:** 2026-12-29
**Gate:** **Stage 1–2 design documents reviewed before writing source code.**

---

## 1. Exact Dataset & Temporal Split Specification

Generated deterministically by `scripts/generate_synthetic_data.py --seed 42`:

- **Subjects (`12` total across 3 realistic funding/popularity tiers):**
  - *Large (~55% of loans):* Computer Science (`CS`), Business Administration (`BUS`), Electrical Engineering (`EE`)
  - *Medium (~32% of loans):* Physics (`PHY`), Economics (`ECO`), Psychology (`PSY`), English Literature (`ENG`)
  - *Small / Under-Represented (~13% of loans):* Urdu Classics (`URD`), Botany (`BOT`), Environmental Law (`ENV`), Art History (`ART`), Library Science (`LIS`)
- **Books (`1,200` total):** `1,100` warm books (proportionally richer catalogue in large departments, mirroring real funding skew) + **`100` cold-start new arrivals** (`is_new_arrival = true`, zero loan rows in `loans_anon`, distributed across all 12 subjects including small subjects).
- **Patrons (`2,500` total):** Represented exclusively as 64-char HMAC-SHA256 `user_hash` digests with persona affinities (1 primary subject + 1–2 interdisciplinary secondary subjects) and mild popularity bias simulating real student browsing.
- **Loans (`~35,000–45,000` aggregated `(user_hash, book_id)` rows):** Repeat-loan `count` sampled from shifted geometric/Poisson distribution (`1` to `8`), with timestamps spanning 18 months.
- **Leakage-Free Temporal Split:** For each patron with ≥ 3 warm interactions, oldest ~75% → `train`, middle ~10% → `val`, newest ~15% → `test` (strictly ordered by `last_loan`, zero future-to-past leakage). Patrons with 1–2 loans stay in `train` only. Note: a small subset of warm patrons can be simulated as zero-loan cold users in tests.

---

## 2. Mathematical Specification of F1–F4

### F1 — Implicit Matrix Factorisation (`wALS`)
- Build sparse interaction count matrix $R \in \mathbb{N}_0^{|U| \times |I_{warm}|}$ strictly from `split = 'train'`.
- Preference $p_{ui} = \mathbb{1}(r_{ui} > 0)$ and confidence $c_{ui} = 1 + \alpha r_{ui}$ (configurable $\alpha$, default `20.0`, tested with sensitivity check against log-scaled $1 + \alpha \log(1 + r_{ui})$).
- Minimise weighted least-squares objective with L2 regularisation $\lambda$:
  $$\min_{X, Y} \sum_{u,i} c_{ui}(p_{ui} - x_u^\top y_i)^2 + \lambda \left(\sum_u \|x_u\|_2^2 + \sum_i \|y_i\|_2^2\right)$$
- Baseline comparator: **Popularity Baseline** ranking unseen books by training loan count $\sum_u r_{ui}$ (also optionally total unique borrowers).
- Store warm item vectors $y_i \in \mathbb{R}^k$ ($k=32$ default) into `book_factors` with `is_cold_start = false`.

### F2 — Exposure-Constrained Re-Ranking (`scipy.optimize.milp` / HiGHS)
- **Position exposure weight (DCG examination model):** $e_r = \frac{1}{\log_2(r + 1)}$ for rank $r \in \{1, \dots, K\}$, normalised to total slate exposure $E_K = \sum_{r=1}^K e_r$.
- **Mode A — Per-Slate Integer Position MILP** (valid when $\sum_s \lceil p_{\min, s} \cdot K \rceil \le K$ or integer slot floors $q_s$ satisfy $\sum_s q_s \le K$):
  - Binary variables $x_{i,r} \in \{0, 1\}$ for candidate $i \in C$ at rank $r \in \{1, \dots, K\}$.
  - Objective: $\max \sum_{i \in C} \sum_{r=1}^K (\tilde{s}_{u,i} \cdot e_r) x_{i,r}$, where $\tilde{s}_{u,i}$ is min-max scaled predicted affinity score.
  - Constraints: $\sum_r x_{i,r} \le 1$ (each book at most once); $\sum_i x_{i,r} = 1$ (each rank filled once); $\sum_{i \in C_s} \sum_r x_{i,r} \ge q_s$ (integer slot floor) and/or $\sum_{i \in C_s} \sum_r e_r x_{i,r} \ge p_{\min, s} \cdot E_K$ (position-weighted share floor).
- **Mode B — Rolling-Budget / Cohort Exposure MILP** (default for `|S| = 12 > K = 10` and continuous minimum share $p_{\min, s}$):
  - Tracks cumulative served exposure $A_s$ and total exposure $T = \sum_s A_s$ for the active `run_id` in `exposure_log`.
  - Deficit for subject $s$ after adding the next slate: $d_s = \max\big(0, p_{\min, s}(T + E_K) - A_s\big)$.
  - **Shipped implementation (honest description of what is actually built and proven):** each slate is re-ranked by an **exact** position-weighted binary-assignment MILP over that slate (variables $x_{i,r}\in\{0,1\}$, objective $\max \sum_{i,r} (\tilde{s}_{u,i} + \gamma\,\hat{d}_{s(i)}) e_r x_{i,r}$, constraints: each book at most once, each rank filled once, hard slot floors). The hard slot floors themselves are allocated by a **deficit-driven heuristic**, not a global batch MILP: subjects are processed in descending deficit order and granted $\min(\lceil d_s / e_K\rceil, 2)$ slots per slate (capped at 2), bounded by candidate availability and remaining slots. The guarantee that cumulative cohort share $\frac{A_s}{T} \ge p_{\min, s}$ for **every** subject over a serving batch of $U$ users is therefore **empirically verified, not mathematically proven**: it is checked by automated assertions over real cohorts (unit test with 80 users × 12 subjects, `top_k=10`; full F4 sweep reports `constraint_met=True` at every feasible floor), and it depends on cohort size, deficit ordering, and per-subject candidate availability. A true batch-exact MILP (one global assignment over all $U$ users) was considered but **not implemented** — it is a possible future hardening step, not a current guarantee. Do not claim a formal proof of the cohort guarantee in oral defense; claim verified-by-construction-and-test behaviour and state the heuristic slot cap as the known limitation.
- **Hard Validation Guard:** Reject `sum(p_min) > 1.0`, negative shares, `per_slate` floor sum `> K`, or subjects with 0 available candidate books with HTTP `422`.

### F3 — Cold Start with Content
- Concatenate `title + " " + subject_name + " " + keywords + " " + description` → `TfidfVectorizer(ngram_range=(1,2), max_features=3000, sublinear_tf=True)`.
- Horizontally stack one-hot `subject_code` (`OneHotEncoder`).
- Fit `Ridge(alpha=...)` (select `alpha ∈ {0.1, 1.0, 10.0, 50.0, 100.0}` on an 80/20 warm-book validation split — **pseudo-cold-start holdout**).
- Project every cold-start book (`is_new_arrival = true` or missing from `loans_anon`) into $\mathbb{R}^k$; optionally match mean norm of warm vectors (compare raw vs. norm-matched cosine similarity and RMSE on held-out warm books!).
- Save vectors to `book_factors` with `is_cold_start = true`.
- Verify new books actually appear in top-K recommendations (report cold-start exposure count & share on test requests, AND verify via automated test!).

### F4 — Trade-Off Analysis
- Evaluate across constraint floor grid $p_{\min} \in \{0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.0833, 0.10\}$ (note: `0.10 * 12 = 1.20` explicitly marked `feasible = false` to demonstrate exact boundary handling).
- Metrics computed on held-out `split = 'test'` patrons:
  - **Recall@10** & **NDCG@10** (vs. Popularity Baseline and unconstrained wALS at `p_min = 0.0`)
  - **Subject coverage:** $|\{s : E_s > 0\}| / |S|$
  - **Item catalogue coverage:** unique recommended books / total books
  - **Gini exposure coefficient** across subjects:
    $$G = \frac{\sum_{i=1}^{|S|} \sum_{j=1}^{|S|} |E_i - E_j|}{2 |S| \sum_{i=1}^{|S|} E_i}$$
    (`0.0` = perfectly equal exposure, `1.0` = concentrated in 1 subject)
  - **Min observed subject share:** $\min_s (E_s / \sum_j E_j)$ — directly compared against $p_{\min}$!
  - **Average MILP solver latency (ms)**
- Outputs saved to `tradeoff_evaluations`, `exposure_log`, and `artifacts/tradeoff_curve.png`, `artifacts/tradeoff_results.csv`, `artifacts/tradeoff_results.json`.

---

## 3. Layered Build Sequence (Matches Book Part 4 Stage 3 & Brief Section 10)

| Layer / Week | Deliverable | Exit Check (Must Pass Before Moving On) |
| --- | --- | --- |
| **Layer 0 (Week 1 end)** | Repo config (`user.name`/`user.email`), `pyproject.toml`/`requirements.txt`, `.env.example`, SQLAlchemy models + Alembic migration, `scripts/generate_synthetic_data.py` | Clean synthetic data generated, schema migrated cleanly, privacy check passes (no PII) |
| **Layer 1 — F1 (Week 2)** | `als_trainer.py`, `popularity_baseline.py`, unit tests, persist `book_factors` + `model_runs` | `pytest tests/unit/test_f1_als.py` passes; held-out Recall@10 vs. popularity baseline measured honestly |
| **Layer 2 — F2 (Week 3)** | `constraints.py`, `milp_reranker.py` (Mode A + Mode B + `422` guard), `exposure_log` updates | `pytest tests/unit/test_f2_reranker.py` passes; min exposure guaranteed; infeasible constraint rejected cleanly |
| **Layer 3 — F3 (Week 4)** | `cold_start.py` (TF-IDF + Ridge), pseudo-cold-start eval, `POST /books` live projection | `pytest tests/unit/test_f3_cold_start.py` passes; newly added cold-start book appears in recommendations |
| **Layer 4 — F4 (Week 5)** | `metrics.py`, `tradeoff.py`, `plots.py` (accuracy–coverage–Gini curve), CLI export | `pytest tests/unit/test_f4_tradeoff.py` passes; PNG/CSV/JSON artifacts generated from real sweep |
| **Layer 5 — API & UI** | FastAPI routes, Pydantic schemas, static HTML/JS/Chart.js portal (offline-bundled Chart.js), integration tests | `pytest tests/integration/` passes; all 4 tabs usable end-to-end |
| **Layer 6 — Package & Verify (Week 6)** | `Dockerfile`, `docker-compose.yml`, `bootstrap.py`, `README.md`, 10–20p Technical PDF + AI disclosure, demo script (5–8 min), clean `v1.0` ZIP self-check | Exact clean-extract test passes using `README.md` only; ZIP < 500 MB; Docker Compose actually run and verified |

---

## 4. Test Matrix (Mapped to Brief Section 9)

| Test ID | Brief Section 9 Item | Test File | Concrete Assertion |
| --- | --- | --- | --- |
| T1 | wALS confidence weighting & training | `tests/unit/test_f1_als.py` | Factor matrix finite, shape `(n_warm, k)`, repeat loans increase factor affinity over single loans vs. unweighted check; `Recall@10` computed vs. popularity baseline without NaN/leakage |
| T2 | Temporal split leakage guard | `tests/unit/test_data_split.py` | Every `test` row timestamp ≥ every `train` row timestamp per patron; cold-start books have zero rows in `loans_anon` |
| T3 | **Min exposure guarantee (Required)** | `tests/unit/test_f2_reranker.py` | Both Mode A (`per_slate` integer floors) and Mode B (cohort sweep) satisfy `observed_share[s] >= min_share[s] - 1e-6` for every subject `s` |
| T4 | Infeasible constraint failure case | `tests/unit/test_f2_reranker.py` + `tests/integration/test_api.py` | Requesting `min_subject_share = 0.15` across 12 subjects (`1.80 > 1.0`) returns HTTP `422` with `INFEASIBLE_EXPOSURE_CONSTRAINT` and writes zero corrupted rows |
| T5 | **Recall@10 vs. popularity baseline (Required)** | `tests/unit/test_f4_tradeoff.py` | Evaluation produces numeric `recall_at_10`, `ndcg_at_10`, and `popularity_recall_at_10` on held-out test set; higher constraint floors monotonically raise/maintain `min_observed_share` (within feasible grid) |
| T6 | **New books appear after cold-start projection (Required)** | `tests/unit/test_f3_cold_start.py` + `tests/integration/test_api.py` | Adding a brand-new book via `POST /api/v1/books` creates a finite `book_factors` vector (`is_cold_start=true`) and surfaces it in top-10 recommendations for matching-subject patrons / fairness sweep |
| T7 | Cold-start user fallback | `tests/integration/test_api.py` | Requesting recommendations for an unseen `user_hash` returns `200` with `user_state: "cold_start"` and obeys fairness constraints |
| T8 | Gini & coverage math | `tests/unit/test_f4_tradeoff.py` | Gini equals `0.0` on uniform exposure and approaches `1 - 1/|S|` on single-subject exposure |
| T9 | Privacy & security | `tests/integration/test_privacy_security.py` | `user_hash` matches 64-hex HMAC-SHA256; path traversal on artifact download returns `400`/`404`; no raw patron token persisted in DB |
| T10 | Clean end-to-end API flow | `tests/integration/test_e2e_flow.py` | `health` → `train` → `recommendations` → `add cold book` → `recommendations` → `exposure` → `tradeoff` all succeed on fresh DB |

---

## 5. Planned Demo Failure Case (Brief Section 16, 5–8 Min Video Order)

Order in demo video: **F1** (wALS train + Recall@10 vs. popularity) → **F2** (unconstrained vs. MILP fair re-ranking + `exposure_log` floor met) → **F3** (add a brand-new small-subject book with zero loans, project, see it appear in recommendations) → **F4** (trade-off curve Recall@10 vs. subject coverage & Gini + artifact export) → **Failure Case** (submit `min_subject_share = 0.15` across 12 subjects = `1.80 > 1.00`, observe live HTTP `422 INFEASIBLE_EXPOSURE_CONSTRAINT` banner with exact diagnostic JSON and zero corrupted `exposure_log` entries) → live `pytest` output wrap-up.
