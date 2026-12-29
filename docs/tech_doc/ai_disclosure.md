# AI Usage Disclosure — Project 06.2

Per M-Tech Student Project Book Part 4 (p. 6) and Part 5 Item 4 (p. 7), this disclosure records which parts were drafted or generated with AI assistance and which parts must be reviewed, verified, and defended by Nemat Ullah.

## 1. Tools Used

| Tool | Purpose | Scope |
| --- | --- | --- |
| AI-assisted development tools | Planning templates, modular Python/FastAPI/SQLAlchemy scaffolding, synthetic data generator, MILP & wALS implementation, HTML/CSS/JS dashboard, pytest suite, Dockerfile/Compose, and technical report generator script | Stage 1–2 planning docs, `src/`, `scripts/`, `tests/`, `alembic/`, `docs/`, `README.md` |

## 2. Component-Level Disclosure

| Module / Document | AI-Generated / Assisted Parts | Automated Verification Executed | Human Check / Sign-Off Required by Nemat Ullah |
| --- | --- | --- | --- |
| `docs/planning/*` | Initial drafts of business summary, architecture, schema, interfaces, ADRs, F1–F4 plan | Checked against M-Tech Project Book pp. 47–48 before coding | Verify own-words understanding of every ADR & trade-off before Week 3/5 review |
| `src/core/*` & `alembic/*` | Config, SQLAlchemy 2.x schema, HMAC-SHA256 helper, filename allowlist, migration | Pytest privacy/security & DB integration tests | Inspect `USER_HASH_SALT` rotation note & exact brief column names |
| `scripts/generate_synthetic_data.py` | Skewed 12-subject synthetic university corpus + temporal split | Temporal leakage unit test (`test_data_split.py`) | Verify subject distributions & zero PII statement |
| `src/models/*` (F1 & F3) | `implicit` wALS wrapper, popularity baseline, TF-IDF + CV Ridge cold-start projector | Unit tests + full evaluation CLI | Defend confidence scaling `c_ui = 1 + α·r` and Ridge norm matching |
| `src/reranker/*` (F2) | Dual-mode HiGHS MILP re-ranker & `422` validation guard | Unit & API tests (incl. 12-subject `K=10` cohort & `1.80` failure case) | Defend why `rolling_budget` handles `|S| > K` and exact DCG weights |
| `src/evaluation/*` (F4) | Recall@10, NDCG@10, Gini, coverage metrics, Matplotlib charts, sweep runner | Unit tests + exported CSV/JSON/PNG inspection | Interpret accuracy-vs-Gini knee point in oral defense |
| `src/api/*` & `src/web/*` | FastAPI endpoints, Pydantic v2 schemas, offline Chart.js 4-tab portal | Integration & E2E API tests | Walk through UI live before recording demo video |
| `Dockerfile`, `docker-compose.yml` | Multi-service PostgreSQL 16 + FastAPI Compose config | **Unverified locally** (BIOS virtualization off / non-admin shell) | Run `docker compose up --build` on Docker-enabled host before `v1.0` freeze |
| `docs/tech_doc/*` & `README.md` | Technical PDF builder & stranger-ready README | Page-count & visual inspection | Confirm every metric matches live output and sign off final PDF |

## 3. Data, Secrets & Integrity Statement

- Zero real student, library, or personal data were shared with AI tools or bundled in the project.
- Zero real secrets, passwords, or API keys are present in code or Git history.
- Every metric reported in documentation comes directly from executed Python commands on the deterministic synthetic corpus (`--seed 42`).
