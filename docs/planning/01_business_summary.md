# Business Summary — Project 06.2: Recommender System with Fairness Constraints for Library Resources

**Intern:** Nemat ullah (Intern 06, AI / Machine Learning, Semester 7, COMSATS Abbottabad)
**Program:** M-Tech Production & Marketing — Training + Internship Program 2026, Batch 2
**Brief Reference:** Project 06.2, Level 4 (Advanced), Student Project Book pp. 47–48
**Stage:** Stage 1 (One-Page Summary — pre-code review) | **Date:** 2026-12-29

---

## Who Uses the System

1. **University students & patrons** browsing the library catalogue who want relevant reading suggestions beyond the campus bestsellers.
2. **Librarians & collection managers** who need smaller departments and newly acquired books to receive fair visibility without manually curating every list.
3. **Library administrators & M-Tech evaluators** who audit recommendation fairness, accuracy trade-offs, data privacy, and constraint compliance.

## The Problem It Solves

Standard library recommenders trained on historical loan counts amplify popularity bias. Well-funded, high-enrolment departments (such as Computer Science, Business, and Engineering) dominate borrowing logs, so their books keep getting recommended while smaller subjects (such as Urdu Classics, Botany, Environmental Law, or Art History) and brand-new acquisitions with zero loans stay invisible. Patrons miss relevant interdisciplinary material, and collection budgets allocated to smaller departments appear under-used simply because those books are never surfaced.

## Proposed Solution

A fairness-aware library recommender built on three core ideas:

- **Implicit-feedback matrix factorisation (wALS)** learns patron and book representations from anonymised loan counts, assigning higher confidence to repeat loans rather than treating borrowing as a noisy binary signal.
- **Exposure-constrained integer-programme re-ranking** adjusts candidate rankings so every subject receives at least its configured minimum share of position-weighted exposure (supporting both per-slate integer quotas and rolling-budget/cohort shares when subject count exceeds slate size).
- **Content-based cold-start projection** maps newly added books (zero loans) into the same latent factor space from subject and keyword metadata, making new arrivals immediately recommendable.

A transparent analytics dashboard plots the **accuracy vs. subject coverage and Gini exposure trade-off curve** across constraint strengths so librarians pick an operating point with evidence rather than guesswork.

## Scope & Non-Goals

- **In scope:** Synthetic anonymised loan corpus, wALS training job, exact MILP re-ranker, cold-start Ridge projector, trade-off evaluation suite, REST API, lightweight library portal & fairness audit UI, PostgreSQL schema, Docker Compose packaging, and automated tests.
- **Out of scope:** Connecting to a live university ILS/database, collecting real student records, authentication/SSO billing integrations, or full-text PDF book indexing.

## What Counts as Success

1. **F1–F4 working end-to-end** from a clean-extracted ZIP using a single documented README command.
2. **Minimum exposure guarantee:** Every feasible run meets or exceeds the configured minimum subject exposure floor (verified by automated assertions against `exposure_log`), while infeasible requests return an explicit HTTP `422` validation error instead of silently dropping constraints.
3. **Measured accuracy vs. baseline:** Held-out `Recall@10` (and `NDCG@10`) reported honestly against a popularity baseline across unconstrained and constrained operating points.
4. **Cold-start discovery:** Newly inserted books with zero loan history receive latent projections and appear in recommendations.
5. **Privacy & auditability:** Zero personally identifiable patron data (`user_hash` via keyed HMAC-SHA256 only), full accuracy–coverage–Gini trade-off curve generated from real runs, and a complete 10–20 page technical PDF with AI disclosure.
