# Demonstration Video Script & Checklist — Project 06.2

**Project:** Recommender System with Fairness Constraints for Library Resources  
**Intern:** Nemat ullah (Intern 06, AI / Machine Learning, Semester 7, COMSATS Abbottabad)  
**Target Duration:** **6:30–7:15 minutes** (strictly within the book's **5 to 8 minute** rule, Part 5 Item 5 p. 7)  
**Order:** Brief Section 4 exact order — **F1 → F2 → F3 → F4 → One Failure Case → Tests & Wrap**

---

## Segment-by-Segment Script

| Time | Segment | Screen Action | Spoken Points |
| --- | --- | --- | --- |
| `0:00–0:40` | **Intro & Problem** | Show `http://localhost:8000` (Tab 1: Overview), status pills (`DB: connected`, `Model: wals-...`, `Zero PII · HMAC-SHA256`), and Historical Loan Share Skew bar chart | Introduce yourself (Intern 06, Nemat ullah), M-Tech Batch 2. Explain popularity bias: large departments (CS, Business, EE) dominate loans while small subjects (Urdu Classics, Botany, Environmental Law, Art History, Library Science) and new arrivals rarely get surfaced. |
| `0:40–1:40` | **F1: Implicit Matrix Factorisation** | On Tab 1, point to wALS hyperparameters (`k=32`, `alpha=20`, `lambda=0.05`, linear `1 + α·r`). Click **Train wALS & Project Cold-Start** (or show completed run metrics vs. popularity baseline). | Explain Hu–Koren–Volinsky wALS using repeat-loan confidence weights from `loans_anon(user_hash, book_id, count, last_loan)`. Point out leakage-free temporal split (`train`/`val`/`test`), exact held-out `Recall@10` vs. Popularity Baseline, and stored `book_factors(book_id, vector)`. |
| `1:40–2:55` | **F2: Exposure-Constrained Re-Ranking** | Switch to Tab 2 (**Recommendations & F2 Fairness**). Select a sample hashed patron, keep `rolling_budget`, set slider to `4.0%`, click **Generate Fair Recommendations**. Highlight side-by-side **MILP Fair Slate** vs. **Unconstrained wALS Top-K**, rank shift column, `OPTIMAL` solver latency (ms), and the **Subject Exposure Log** table + Gini tag. | Explain DCG position weights `e_r = 1 / log2(r + 1)` solved via exact `scipy.optimize.milp` (HiGHS). Explain why dual-mode (`per_slate` vs. `rolling_budget`) is required when `12` subjects exceed `top_k = 10` (pigeonhole principle), and show persisted rows in `exposure_log(run_id, subject, share)`. |
| `2:55–4:00` | **F3: Cold Start with Content** | Switch to Tab 3 (**Catalogue & F3 Cold Start**). Filter `Cold-start only` to show the 100 zero-loan arrivals already projected. Then submit a **new** small-subject book (e.g., *Himalayan Medicinal Flora Conservation*, subject `BOT`, keywords `ethnobotany, conservation, taxonomy, himalayan flora`). Show the returned `book_id`, `projected_factor_dim=32`, and **Nearest warm neighbours** with cosine similarity. | Explain TF-IDF (unigrams + bigrams) + one-hot subject → CV-tuned multi-output Ridge regression into the wALS latent space, norm-matched to warm vectors. Note pseudo-cold-start cosine similarity and RMSE. Briefly filter/recommend so viewers see cold-start `NEW` books actively eligible and surfaced. |
| `4:00–5:10` | **F4: Trade-Off Analytics** | Switch to Tab 4 (**Trade-Off Analytics**). Show the **Recall@10, NDCG@10 & Gini vs. Min Exposure Floor** chart (with red dashed Popularity Baseline), the **Observed Min Share vs. Requested Floor** chart (`y ≥ x`), and the sweep table showing `feasible = NO` at `10.0%`. Click **PNG Curve** and **CSV** links to show exported artifacts. | Discuss the real measured accuracy-vs-fairness curve honestly: raising the minimum exposure floor reduces Gini inequality and raises subject coverage to 100% with quantified accuracy cost, letting librarians choose an operating point with evidence. |
| `5:10–6:00` | **Failure Case (Mandatory)** | Return to Tab 2. Click **Test 422 Failure (15%)** (`12 × 15% = 180% > 100%`). Pause on the red **HTTP 422 `INFEASIBLE_EXPOSURE_CONSTRAINT`** box showing `total_required_share: 1.8` and `max_feasible_uniform_share: 0.0833`. Optionally show Tab 2 **Subject Exposure Log** remains uncorrupted. | Explain why this matters: instead of crashing with HTTP 500 or **silently dropping fairness constraints**, the validation guard rejects mathematically impossible requests with structured diagnostics and writes zero corrupted rows to PostgreSQL. |
| `6:00–6:50` | **Tests, Privacy & Wrap** | Switch to terminal showing the exact `pytest` command and passed summary (plus `/docs` OpenAPI tab briefly). | Recap exact test results, HMAC-SHA256 zero-PII design (`loans_anon`), transparent AI disclosure in the Technical PDF, and where the README, Dockerfile, and submission ZIP live. Credit **M-Tech Production & Marketing**. |

## Pre-Recording Checklist

- [ ] App started cleanly using the **single documented README command** (`docker compose up --build` once Docker/WSL2 is verified, OR clearly state local mode if recording pre-Docker).
- [ ] Microphone tested, no distracting tabs, no secrets/`.env` visible on screen.
- [ ] Total recording duration verified between **5:00 and 8:00**.
- [ ] Live HTTP `422` failure case triggered on camera (not a screenshot).
- [ ] Terminal test output matches exact numbers reported in Technical PDF and README.
