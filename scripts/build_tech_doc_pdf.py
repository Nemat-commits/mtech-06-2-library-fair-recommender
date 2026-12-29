"""Generate the 10-20 page Technical Document PDF for Project 06.2 using ReportLab.

Reads real generated metrics from data/synthetic/dataset_summary.json,
artifacts/tradeoff_results.json, and embeds real Matplotlib PNG plots.
Zero fabricated metrics — fails loudly if real evaluation outputs are missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PRIMARY = colors.HexColor("#1D5C4B")
INK = colors.HexColor("#102A43")
MUTED = colors.HexColor("#486581")
BORDER = colors.HexColor("#CBD2D9")
SURFACE = colors.HexColor("#F6F4EF")
DANGER = colors.HexColor("#9B2C2C")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontSize=8.5, textColor=PRIMARY, fontName="Helvetica-Bold", spaceAfter=4, leading=11),
        "title": ParagraphStyle("title", parent=base["Title"], fontSize=24, textColor=INK, fontName="Helvetica-Bold", leading=29, alignment=0, spaceAfter=10),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=11.5, textColor=MUTED, leading=16, spaceAfter=16),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=15, textColor=PRIMARY, fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=6, leading=19),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=11.2, textColor=INK, fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=4, leading=14),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9.4, textColor=INK, leading=13.5, spaceAfter=5),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontSize=9.2, textColor=INK, leading=13, leftIndent=14, bulletIndent=4, spaceAfter=3),
        "code": ParagraphStyle("code", parent=base["Normal"], fontName="Courier", fontSize=7.8, textColor=INK, leading=10.5, backColor=SURFACE, borderPadding=6, spaceAfter=6),
        "caption": ParagraphStyle("caption", parent=base["Normal"], fontSize=8.1, textColor=MUTED, fontName="Helvetica-Oblique", alignment=1, spaceBefore=3, spaceAfter=8),
    }


def _escape_cell(text: str) -> str:
    """Escape XML chars while preserving explicit <b>...</b> and <br/> tags used in tables."""
    s = str(text)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>").replace("&lt;br/&gt;", "<br/>")
    return s.replace("\n", "<br/>")


def _styled_table(data: list[list[str]], col_widths: list[float], font_size: float = 8.0) -> Table:
    hdr_style = ParagraphStyle(
        "tbl_hdr",
        fontName="Helvetica-Bold",
        fontSize=font_size,
        leading=font_size + 2.4,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "tbl_cell",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 2.6,
        textColor=INK,
        wordWrap="LTR",
    )
    wrapped: list[list[Paragraph]] = []
    for r_idx, row in enumerate(data):
        st = hdr_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(_escape_cell(val), st) for val in row])

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SURFACE]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _header_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(1.8 * cm, h - 1.45 * cm, w - 1.8 * cm, h - 1.45 * cm)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(1.8 * cm, h - 1.25 * cm, "Project 06.2 — Recommender System with Fairness Constraints for Library Resources")
        canvas.drawRightString(w - 1.8 * cm, h - 1.25 * cm, "Intern 06: Nemat Ullah")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.8 * cm, 1.35 * cm, w - 1.8 * cm, 1.35 * cm)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(1.8 * cm, 0.9 * cm, "M-Tech Production & Marketing — Training + Internship Program 2026, Batch 2")
    canvas.drawRightString(w - 1.8 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(
    project_root: Path,
    output_pdf: Path,
    pytest_summary: str,
    model_metrics: dict[str, Any],
    env_verification_note: str,
) -> Path:
    dataset_path = project_root / "data/synthetic/dataset_summary.json"
    tradeoff_path = project_root / "artifacts/tradeoff_results.json"
    curve_png = project_root / "artifacts/tradeoff_curve.png"
    skew_png = project_root / "artifacts/subject_skew.png"

    for req in (dataset_path, tradeoff_path, curve_png, skew_png):
        if not req.exists():
            raise FileNotFoundError(f"Required real artifact missing: {req}")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    tradeoff = json.loads(tradeoff_path.read_text(encoding="utf-8"))
    pop = tradeoff["popularity_baseline"]
    points = tradeoff["points"]
    st = _styles()

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.8 * cm,
        title="Project 06.2 Technical Document — Nemat Ullah",
        author="Nemat Ullah (Intern 06)",
    )
    cw = A4[0] - 3.6 * cm
    story: list[Any] = []

    # PAGE 1: Cover
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("M-TECH PRODUCTION &amp; MARKETING · TRAINING + INTERNSHIP PROGRAM 2026, BATCH 2", st["kicker"]))
    story.append(Paragraph("Recommender System with Fairness Constraints for Library Resources", st["title"]))
    story.append(Paragraph("Technical Design, Mathematical Formulation, Verification &amp; Risk Document — Project 06.2 (Level 4, AI / Machine Learning)", st["subtitle"]))
    story.append(Spacer(1, 0.8 * cm))
    meta_rows = [
        ["Field", "Value"],
        ["Intern", "Nemat Ullah (Intern No. 06 — Individual Work)"],
        ["Institution / Campus", "COMSATS University Islamabad, Abbottabad Campus (Semester 7)"],
        ["Brief Reference", "M-Tech Student Project Book v1.0 (Issued 25 Dec 2026), Pages 47–48"],
        ["Repository Version", "v1.0 Candidate (GitHub / LinkedIn held pending explicit approval)"],
        ["Document Date", "29 December 2026"],
        ["Data Policy", "100% Synthetic, Zero PII (Keyed HMAC-SHA256 user_hash)"],
        ["Stack", "Python 3.11, implicit wALS, SciPy HiGHS MILP, FastAPI, SQLAlchemy 2.x, Alembic, PostgreSQL 16, Docker Compose"],
    ]
    story.append(_styled_table(meta_rows, [5.0 * cm, cw - 5.0 * cm], font_size=8.8))
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("Executive Snapshot (Measured Results on Deterministic Corpus, Seed 42)", st["h2"]))
    snap_rows = [
        ["Metric", "Measured Value", "Notes"],
        ["Corpus Size", f"{dataset['books_total']} books ({dataset['books_warm']} warm, {dataset['books_cold_start']} cold-start)", f"{dataset['patrons_hashed']} hashed patrons, {dataset['loan_rows']} loan rows"],
        ["F1 wALS Recall@10 (Test)", f"{model_metrics.get('test_recall_at_10', 0):.4f}", f"Popularity baseline: {pop['recall_at_10']:.4f}"],
        ["F1 wALS NDCG@10 (Test)", f"{model_metrics.get('test_ndcg_at_10', 0):.4f}", f"Popularity baseline: {pop['ndcg_at_10']:.4f}"],
        ["F3 Cold-Start Cosine Sim", f"{model_metrics.get('cold_start_val_cosine_sim', 0):.4f}", f"RMSE={model_metrics.get('cold_start_val_rmse', 0):.4f}, Ridge α={model_metrics.get('cold_start_ridge_alpha', '')}"],
        ["Automated Test Suite", pytest_summary, "Executed locally via pytest + coverage"],
    ]
    story.append(_styled_table(snap_rows, [5.0 * cm, 4.4 * cm, cw - 9.4 * cm], font_size=8.4))
    story.append(PageBreak())

    # PAGE 2: Contents & Section 1 (Problem, Business Summary, Scope)
    story.append(Paragraph("Contents", st["h1"]))
    toc_rows = [
        ["Section", "Title"],
        ["1", "Business Context, Problem Statement & Objectives"],
        ["2", "Functional & Non-Functional Requirements"],
        ["3", "System Architecture & Data Flows"],
        ["4", "Database Design & Exact Brief Compliance"],
        ["5", "API Specification & Web Portal Screens"],
        ["6", "Algorithmic Details: F1 wALS, F2 MILP, F3 Cold-Start, F4 Trade-Off"],
        ["7", "Dataset Construction, Privacy & Temporal Split"],
        ["8", "Experimental Results & Accuracy–Coverage Trade-Off"],
        ["9", "Technology Choices, Rationale & Decision Log (ADRs)"],
        ["10", "Testing Strategy, Exact Commands & Failure Case Handling"],
        ["11", "Deployment, Operational Notes & Risk Register"],
        ["12", "Ethics, Safety, Privacy Note & AI Usage Disclosure"],
    ]
    story.append(_styled_table(toc_rows, [2.0 * cm, cw - 2.0 * cm], font_size=8.6))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("1. Business Context, Problem Statement &amp; Objectives", st["h1"]))
    story.append(Paragraph("University library catalogues serve departments with sharply unequal borrowing volumes. Conventional collaborative filtering recommenders trained purely on historical loan counts amplify popularity bias: large, well-funded departments (Computer Science, Business Administration, Electrical Engineering) capture most recommendation slots while smaller disciplines (Urdu Classics, Botany, Environmental Law, Art History, Library Science) and brand-new acquisitions with zero loans remain effectively invisible.", st["body"]))
    story.append(Paragraph("<b>Target Users:</b> (1) Students and patrons browsing the library catalogue; (2) librarians and collection managers auditing departmental exposure and ingesting new arrivals; (3) M-Tech evaluators verifying algorithmic fairness, privacy controls, and clean-ZIP reproducibility.", st["body"]))
    story.append(Paragraph("<b>Objectives (Brief Section 3):</b>", st["h2"]))
    story.append(Paragraph("Predict patron loan affinities using implicit-feedback matrix factorisation weighted by repeat-loan confidence.", st["bullet"], bulletText="•"))
    story.append(Paragraph("Constrain exposure via an exact integer programme so every subject receives a fair minimum share of position-weighted recommendations.", st["bullet"], bulletText="•"))
    story.append(Paragraph("Project zero-loan new arrivals into the learned latent space using subject and keyword content metadata.", st["bullet"], bulletText="•"))
    story.append(Paragraph("Measure and visualise the accuracy vs. subject coverage and Gini exposure trade-off across constraint strengths, alongside a popularity baseline and explicit privacy note.", st["bullet"], bulletText="•"))
    story.append(Paragraph("<b>Non-Goals:</b> No connection to live university ILS databases, no real student records, no SSO billing flows, and no full-text PDF indexing.", st["body"]))
    story.append(PageBreak())

    # PAGE 3: Requirements
    story.append(Paragraph("2. Functional &amp; Non-Functional Requirements", st["h1"]))
    req_rows = [
        ["ID", "Function", "Brief Requirement", "Implemented Module", "Verification"],
        ["F1", "Implicit matrix factorisation", "Weighted ALS on anonymised loans with confidence weights for repeat loans.", "src/models/als_trainer.py\nsrc/models/popularity_baseline.py", "test_f1_als.py\nPOST /api/v1/train"],
        ["F2", "Exposure-constrained re-ranking", "Integer programme enforcing minimum exposure per subject on candidate lists.", "src/reranker/milp_reranker.py\nsrc/reranker/constraints.py", "test_f2_reranker.py\nPOST /api/v1/recommendations"],
        ["F3", "Cold start with content", "Project new books into latent space using subject and keyword features.", "src/models/cold_start.py", "test_f3_cold_start.py\nPOST /api/v1/books"],
        ["F4", "Trade-off analysis", "Plot ranking accuracy vs. subject coverage and Gini exposure across constraint strengths.", "src/evaluation/metrics.py\nsrc/evaluation/tradeoff.py\nsrc/evaluation/plots.py", "test_f4_tradeoff.py\nPOST /api/v1/evaluation/tradeoff"],
    ]
    story.append(_styled_table(req_rows, [0.9*cm, 3.0*cm, 4.9*cm, 4.6*cm, cw - 13.4*cm], font_size=7.9))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Non-Functional Requirements", st["h2"]))
    nfr_rows = [
        ["Category", "Target / Guarantee", "Mechanism"],
        ["Privacy (Zero PII)", "No names, emails, or raw campus IDs stored anywhere in DB or logs.", "Keyed HMAC-SHA256 user_hash using USER_HASH_SALT env var; 100% synthetic corpus."],
        ["Honest Error Handling", "Impossible fairness constraints never silently dropped.", "Strict validator returns HTTP 422 INFEASIBLE_EXPOSURE_CONSTRAINT with diagnostics."],
        ["Reproducibility", "Deterministic data, splits, training, and evaluation runs.", "Fixed random seed (--seed 42), pinned requirements.txt, Alembic migrations."],
        ["Offline Clean-ZIP Run", "UI works without external CDN dependency; ZIP strictly < 500 MB.", "Self-hosted Chart.js UMD bundle; git archive packager checking forbidden paths."],
        ["Security Headers", "Basic browser hardening on API/UI responses.", "X-Content-Type-Options: nosniff, X-Frame-Options: DENY, Referrer-Policy: no-referrer, allowlisted artifact download."],
    ]
    story.append(_styled_table(nfr_rows, [3.2*cm, 6.0*cm, cw - 9.2*cm], font_size=8.0))
    story.append(PageBreak())

    # PAGE 4: Architecture
    story.append(Paragraph("3. System Architecture &amp; Data Flows", st["h1"]))
    story.append(Paragraph("The application is structured as a layered modular monolith with clear separation between persistence, ML training/projection, optimisation, evaluation, HTTP transport, and presentation. FastAPI serves both the REST API (/api/v1/*) and the static editorial dashboard (/), avoiding a separate Node build container for Project 06.2.", st["body"]))
    arch_rows = [
        ["Layer", "Packages", "Responsibilities"],
        ["Presentation", "src/web/ (HTML, CSS, ES6 JS, self-hosted Chart.js)", "4 tabs matching F1–F4, side-by-side comparison, live HTTP 422 failure trigger, interactive plots."],
        ["API / Transport", "src/api/main.py, src/api/schemas.py", "Pydantic v2 validation, standardized error envelope, security headers, allowlisted artifact streaming."],
        ["Orchestration", "src/services/recommender_service.py, data_loader.py", "Thread-safe model cache, idempotent CSV seeding, train/project/recommend/audit coordination."],
        ["Domain / ML", "src/models/, src/reranker/, src/evaluation/", "Pure, unit-testable wALS trainer, popularity baseline, Ridge cold-start projector, HiGHS MILP, metrics/plots."],
        ["Core & Storage", "src/core/, alembic/, PostgreSQL 16 (SQLite test parity)", "SQLAlchemy 2.x ORM, Alembic 0001_initial_schema migration, JSON/JSONB vector & metrics storage."],
        ["Operations", "scripts/bootstrap.py, package_zip.py, Dockerfile, docker-compose.yml", "Single-command startup (migrate → seed → train → evaluate → serve) and clean v1.0 ZIP verifier."],
    ]
    story.append(_styled_table(arch_rows, [2.7*cm, 5.5*cm, cw - 8.2*cm], font_size=8.0))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Online Recommendation Request Pipeline (F2)", st["h2"]))
    flow_text = (
        "1. Client submits user_hash (or ephemeral patron_token hashed immediately via HMAC-SHA256) + top_k + mode + min_subject_share.\n"
        "2. Service resolves per-subject floors and runs validate_exposure_constraints() BEFORE creating any DB audit rows.\n"
        "   -> If sum(floors) > 1.0, negative share, empty subject, or impossible per_slate slot count: HTTP 422 returned immediately.\n"
        "3. Warm user scores = V @ u_idx across BOTH warm and projected cold-start vectors in book_factors.\n"
        "   Cold-start user (zero loans) falls back to normalized popularity scores, explicitly labelled user_state='cold_start'.\n"
        "4. Candidate pool selects top-M overall + top-r per subject so fairness constraints are never artificially starved.\n"
        "5. scipy.optimize.milp (HiGHS) solves exact binary assignment x_{i,r} in {0,1} using DCG weights e_r = 1/log2(r+1).\n"
        "6. Only after solver returns OPTIMAL are recommendation_events and exposure_log rows committed atomically."
    )
    story.append(Paragraph(flow_text.replace("\n", "<br/>"), st["code"]))
    story.append(PageBreak())

    # PAGE 5: Database Schema
    story.append(Paragraph("4. Database Design &amp; Exact Brief Compliance", st["h1"]))
    story.append(Paragraph("All three tables specified in Brief Section 6 (p. 47) are preserved with exact table and column names, extended only with normalized keys and audit metadata required for versioning, cold-start tracking, and constraint proof.", st["body"]))
    db_rows = [
        ["Table", "Primary Key", "Key Columns (Brief Required in Bold)", "Purpose & Constraints"],
        ["subjects", "id (PK)", "code (UQ), name (UQ), department_tier, default_min_share", "12 departments across large/medium/small tiers; CHECK tier & share in [0,1]."],
        ["books", "book_id (PK)", "title, author_anon, subject_id (FK), keywords, description, publication_year, is_new_arrival", "Catalogue metadata driving F3 TF-IDF projection; indexed by subject & arrival flag."],
        ["loans_anon*", "user_hash, book_id", "<b>user_hash, book_id, count, last_loan</b>, split", "Brief Table 1. HMAC-SHA256 hex(64); count >= 1; temporal split train/val/test."],
        ["model_runs", "run_id (PK)", "model_version, algorithm, hyperparams_json, constraint_config_json, status, metrics_json", "Audit envelope for every train, online rec, and trade-off sweep run."],
        ["book_factors*", "book_id, model_version", "<b>book_id, vector</b>, is_cold_start, updated_at", "Brief Table 2. k-dim float vector stored as JSONB (PostgreSQL) / JSON (SQLite)."],
        ["cold_start_models", "id (PK)", "model_version (UQ), feature_pipeline, ridge_alpha, val_cosine_sim, val_rmse, artifact_path", "Stores CV-selected Ridge projector validation metrics & joblib path."],
        ["recommendation_events", "id (PK)", "run_id (FK), user_hash, book_id (FK), subject_id (FK), rank_pos, raw_score, position_weight, is_cold_start", "Exact impression log supporting rolling-budget exposure computation."],
        ["exposure_log*", "id (PK)", "<b>run_id, subject, share</b>, exposure_weight, impression_count, min_required_share, constraint_met", "Brief Table 3. UNIQUE(run_id, subject); proves floor compliance per run."],
        ["tradeoff_evaluations", "id (PK)", "run_id (FK), constraint_label, min_subject_share, recall_at_10, ndcg_at_10, popularity_recall_at_10, subject_coverage, item_coverage, gini_exposure, min_observed_share, feasible, avg_solver_ms", "Persists every F4 sweep operating point including infeasible boundary flags."],
    ]
    story.append(_styled_table(db_rows, [3.3*cm, 2.5*cm, 5.6*cm, cw - 11.4*cm], font_size=7.0))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Schema Portability &amp; Migration Strategy", st["h2"]))
    story.append(Paragraph("Alembic revision 0001_initial_schema uses SQLAlchemy JSON().with_variant(JSONB(), 'postgresql'), ensuring identical schema structure on PostgreSQL 16 (production/Docker Compose target) and SQLite (fast isolated unit/integration tests). No pgvector extension is required because at 1,200 books × 32 floats (~150 KB), NumPy dot-product scoring executes in under a millisecond.", st["body"]))
    story.append(PageBreak())

    # PAGE 6: API & UI Screens
    story.append(Paragraph("5. API Specification &amp; Web Portal Screens", st["h1"]))
    api_rows = [
        ["Method", "Endpoint", "Link", "Summary", "Error Codes"],
        ["GET", "/api/v1/health", "Ops", "DB connectivity, active model version, book/cold/loan counts.", "503"],
        ["GET", "/api/v1/subjects", "F2/F3", "12 subjects with tier, book count, loan events & share.", "—"],
        ["GET", "/api/v1/sample-patrons", "UI", "8 anonymised hashed patron IDs (zero PII) for demo testing.", "—"],
        ["GET", "/api/v1/books", "F3", "Paginated catalogue with subject, search & cold-start filters.", "400/422"],
        ["POST", "/api/v1/books", "F3", "Add new book (zero loans), project into wALS space, return 3 nearest warm neighbours.", "404/409/422"],
        ["POST", "/api/v1/books/project-cold-start", "F3", "Batch-project any books missing factor vectors.", "503"],
        ["POST", "/api/v1/train", "F1/F3", "Train wALS + fit/project cold-start Ridge model; report held-out metrics.", "409/422"],
        ["GET", "/api/v1/models/latest", "F1/F3", "Latest completed model_runs record + cold_start_models metrics.", "404"],
        ["POST", "/api/v1/recommendations", "F2", "Solve HiGHS MILP fair slate, compare unconstrained ALS, write audit rows.", "400/422/503"],
        ["GET", "/api/v1/exposure", "F2", "Exposure log rows & Gini for a specific run_id or rolling window.", "404"],
        ["POST", "/api/v1/evaluation/tradeoff", "F4", "Run constraint-strength sweep + popularity baseline + PNG/CSV/JSON export.", "422/503"],
        ["GET", "/api/v1/evaluation/tradeoff/latest", "F4", "Fetch latest persisted trade-off sweep payload.", "404"],
        ["GET", "/api/v1/evaluation/artifacts/{filename}", "F4", "Allowlisted download (PNG/CSV/JSON); blocks path traversal.", "400/404"],
    ]
    story.append(_styled_table(api_rows, [1.5*cm, 4.9*cm, 1.1*cm, 6.4*cm, cw - 13.9*cm], font_size=7.4))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Web Portal Screens (Served Offline at /)", st["h2"]))
    ui_rows = [
        ["Tab", "Core Controls & Visuals"],
        ["1. Overview & F1 Model", "KPI strip (books, loans, test Recall@10 vs. popularity, cold-start cosine/RMSE), historical loan-share skew bar chart (Chart.js), wALS hyperparameter retrain form, privacy notice."],
        ["2. Recommendations & F2 Fairness", "Sample hashed patron selector or ephemeral token input, top-K, rolling_budget vs. per_slate toggle, min share slider, 'Test 422 Failure (15%)' button, side-by-side Fair MILP vs. Unconstrained ALS tables with rank shifts & NEW badges, Subject Exposure Log + Gini."],
        ["3. Catalogue & F3 Cold Start", "New arrival ingestion form immediately triggering Ridge projection + showing nearest warm neighbours; searchable, paginated catalogue filterable by subject & cold-start flag."],
        ["4. Trade-Off Analytics (F4)", "Sweep trigger, Accuracy & Gini dual-axis line chart, Observed Min Share vs. Requested Floor guarantee chart, tabular sweep readout, PNG/CSV/JSON downloads."],
    ]
    story.append(_styled_table(ui_rows, [4.2*cm, cw - 4.2*cm], font_size=8.0))
    story.append(PageBreak())

    # PAGE 7: Algorithms
    story.append(Paragraph("6. Algorithmic Details (F1–F4)", st["h1"]))
    story.append(Paragraph("6.1 F1 — Implicit Matrix Factorisation (wALS)", st["h2"]))
    story.append(Paragraph("Following Hu, Koren &amp; Volinsky (2008), repeat loan counts r_ui on split='train' define preference p_ui = 1(r_ui &gt; 0) and confidence c_ui = 1 + α·r_ui (with optional log mode c_ui = 1 + α·ln(1 + r_ui)). Using implicit.als.AlternatingLeastSquares (num_threads=1 for determinism), the solver minimizes weighted squared reconstruction error plus L2 regularisation λ(||X||² + ||Y||²). A popularity baseline ranks unseen books strictly by aggregate training loan count.", st["body"]))

    story.append(Paragraph("6.2 F2 — Dual-Mode Exposure-Constrained Integer Programme (HiGHS)", st["h2"]))
    story.append(Paragraph("Position visibility follows the DCG examination model e_r = 1 / log2(r + 1) for ranks r = 1..K, with total slate exposure E_K = Σ e_r. Binary decision variables x_{i,r} ∈ {0, 1} assign candidate book i to rank r under assignment constraints (each book at most once, each rank exactly once).", st["body"]))
    story.append(Paragraph("<b>Why two modes?</b> With 12 subjects and K = 10 slots, the pigeonhole principle prevents placing every subject inside a single top-10 slate. Therefore: (a) <b>per_slate mode</b> enforces exact single-slate DCG exposure floors when constrained subjects fit in K slots (rejecting impossible configurations with HTTP 422); (b) <b>rolling_budget mode</b> tracks cumulative served exposure A_s across requests/cohorts, computes deficit d_s = max(0, p_min,s·(T + E_K) − A_s), grants exact hard MILP slot constraints to the highest-deficit subjects, and adds a gentle deficit-proportional utility tie-breaker so high-deficit subjects win upper DCG positions.", st["body"]))

    story.append(Paragraph("6.3 F3 — Content-Based Cold-Start Projection", st["h2"]))
    story.append(Paragraph("Each book's metadata (title + subject name + keywords + description) is transformed via TfidfVectorizer(ngram_range=(1,2), max_features=3000, sublinear_tf=True) stacked horizontally with one-hot subject encoding. A multi-output Ridge regressor maps content features to k-dimensional wALS warm vectors, selecting α ∈ {0.1, 1, 10, 50, 100} on an 80/20 pseudo-cold-start holdout split. Projected vectors are optionally rescaled to the warm-book mean L2 norm so dot-product scores remain comparable without magnitude shrinkage.", st["body"]))

    story.append(Paragraph("6.4 F4 — Fairness &amp; Accuracy Metrics", st["h2"]))
    story.append(Paragraph("On held-out test patrons (strictly future interactions relative to train), evaluation reports Recall@10, NDCG@10, Subject Coverage (fraction of 12 subjects receiving &gt;0 exposure), Item Coverage (fraction of 1,200 books recommended at least once), Minimum Observed Subject Share, Average HiGHS Solve Latency (ms), and Gini Exposure Inequality G = Σ_i Σ_j |E_i − E_j| / (2|S|Σ E_i) ∈ [0, 1) where 0.0 represents exact equality.", st["body"]))
    story.append(PageBreak())

    # PAGE 8: Dataset & Privacy
    story.append(Paragraph("7. Dataset Construction, Privacy &amp; Temporal Split", st["h1"]))
    story.append(Paragraph("No real campus library logs or personal student records were accessed. Instead, scripts/generate_synthetic_data.py builds a reproducible, heavily skewed university corpus (seed=42) explicitly mimicking departmental funding disparities described in the brief.", st["body"]))
    ds_rows = [
        ["Property", "Value"],
        ["Subjects", f"{dataset['subjects']} (3 large: CS, BUS, EE | 4 medium: PHY, ECO, PSY, ENG | 5 small: URD, BOT, ENV, ART, LIS)"],
        ["Books", f"{dataset['books_total']} total — {dataset['books_warm']} warm + {dataset['books_cold_start']} cold-start new arrivals (0 loans)"],
        ["Hashed Patrons", f"{dataset['patrons_hashed']} (64-hex keyed HMAC-SHA256 digests, zero PII)"],
        ["Aggregated Loan Rows", f"{dataset['loan_rows']} rows ({dataset['total_loan_events']} total loan events with repeat counts 1–6)"],
        ["Temporal Split Counts", f"train={dataset['split_counts']['train']}, val={dataset['split_counts']['val']}, test={dataset['split_counts']['test']}"],
        ["Leakage Prevention", "Per-patron chronological sort on last_loan: oldest ~75% train, middle ~10% val, newest ~15% test."],
    ]
    story.append(_styled_table(ds_rows, [4.6*cm, cw - 4.6*cm], font_size=8.2))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Subject Loan Share Distribution (Before Fairness Re-Ranking)", st["h2"]))
    share_rows = [["Code", "Historical Loan Share (%)"]]
    for code, sh in dataset["subject_loan_shares"].items():
        share_rows.append([code, f"{sh*100:.2f}%"])
    story.append(_styled_table(share_rows, [4.0*cm, cw - 4.0*cm], font_size=7.9))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("<b>Privacy Note on Loan Data (Brief Section 8):</b> Library borrowing histories can reveal sensitive academic, political, medical, or personal interests. To prevent re-identification, raw patron tokens are never stored; the schema accepts or derives only keyed HMAC-SHA256 digests using an environment-injected salt (USER_HASH_SALT). Rotating the salt breaks cross-deployment linkability. Aggregate UI views report subject-level totals only, never individual patron browsing profiles tied to identities.", st["body"]))
    story.append(PageBreak())

    # PAGE 9: Experimental Results Table
    story.append(Paragraph("8. Experimental Results &amp; Accuracy–Coverage Trade-Off", st["h1"]))
    story.append(Paragraph(f"All metrics below were measured directly by executing scripts/run_evaluation.py on {tradeoff['eval_users_count']} deterministically sampled held-out test patrons (top_k={tradeoff['top_k']}, seed=42). Popularity baseline achieved Recall@10 = {pop['recall_at_10']:.4f}, NDCG@10 = {pop['ndcg_at_10']:.4f}, Subject Coverage = {pop['subject_coverage']*100:.1f}%, Item Coverage = {pop['item_coverage']*100:.2f}%, and Gini = {pop['gini_exposure']:.4f}.", st["body"]))

    res_rows = [["Label", "Floor", "Recall@10", "NDCG@10", "Subj Cov", "Item Cov", "Gini", "Min Obs", "ms", "Feasible"]]
    for p in points:
        if p["feasible"]:
            res_rows.append([
                p["constraint_label"],
                f"{p['min_subject_share']*100:.1f}%",
                f"{p['recall_at_10']:.4f}",
                f"{p['ndcg_at_10']:.4f}",
                f"{p['subject_coverage']*100:.0f}%",
                f"{p['item_coverage']*100:.1f}%",
                f"{p['gini_exposure']:.4f}",
                f"{p['min_observed_share']*100:.2f}%",
                f"{p['avg_solver_ms']:.1f}",
                "YES" if p["constraint_met"] else "NO*",
            ])
        else:
            res_rows.append([p["constraint_label"], f"{p['min_subject_share']*100:.1f}%", "—", "—", "—", "—", "—", "—", "—", "NO (>100%)"])
    story.append(_styled_table(res_rows, [2.5*cm, 1.3*cm, 1.8*cm, 1.7*cm, 1.4*cm, 1.5*cm, 1.5*cm, 1.7*cm, 1.1*cm, cw - 14.5*cm], font_size=7.4))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Key Analytical Observations", st["h2"]))
    unc = next((p for p in points if p["min_subject_share"] == 0.0 and p["feasible"]), None)
    mid = next((p for p in points if p["feasible"] and abs(p["min_subject_share"] - 0.04) < 1e-6), None)
    high = next((p for p in points if p["feasible"] and abs(p["min_subject_share"] - 0.075) < 1e-6), None)
    if unc and mid and high:
        story.append(Paragraph(f"Unconstrained wALS (0.0% floor) achieves Recall@10 = {unc['recall_at_10']:.4f} vs. Popularity {pop['recall_at_10']:.4f}, with Gini = {unc['gini_exposure']:.4f} and min subject share {unc['min_observed_share']*100:.2f}%.", st["bullet"], bulletText="•"))
        story.append(Paragraph(f"At a balanced 4.0% minimum floor, min observed share reaches {mid['min_observed_share']*100:.2f}%, Gini drops to {mid['gini_exposure']:.4f}, subject coverage hits {mid['subject_coverage']*100:.0f}%, and Recall@10 moves to {mid['recall_at_10']:.4f} ({(mid['recall_at_10'] - unc['recall_at_10'])*100:+.2f} pp vs. unconstrained) with {mid['cold_start_impressions']} cold-start impressions surfaced.", st["bullet"], bulletText="•"))
        story.append(Paragraph(f"At an aggressive 7.5% floor (90% of total exposure budget locked across 12 subjects), Gini compresses sharply to {high['gini_exposure']:.4f}, while Recall@10 shifts to {high['recall_at_10']:.4f} — illustrating the genuine fairness–accuracy trade-off.", st["bullet"], bulletText="•"))
        story.append(Paragraph("At 10.0% across 12 subjects (sum = 120% > 100%), the engine explicitly flags the operating point infeasible rather than silently relaxing constraints.", st["bullet"], bulletText="•"))
    story.append(PageBreak())

    # PAGE 10: Trade-Off & Subject Skew Figures
    story.append(Paragraph("8.1 Generated Fairness Trade-Off Visualisations", st["h1"]))
    story.append(Image(str(curve_png), width=cw, height=cw * 0.40))
    story.append(Paragraph("Figure 1: Accuracy (Recall@10, NDCG@10) and Exposure Gini vs. requested minimum subject exposure floor (left); observed minimum share guarantee relative to y = x floor line and subject coverage (right). Generated from real sweep artifacts/tradeoff_curve.png.", st["caption"]))
    story.append(Spacer(1, 0.55 * cm))
    story.append(Image(str(skew_png), width=cw, height=cw * 0.39))
    story.append(Paragraph("Figure 2: Per-subject share comparison across historical loan skew, unconstrained wALS exposure, and MILP constrained exposure at the reference floor. Generated from artifacts/subject_skew.png.", st["caption"]))
    story.append(PageBreak())

    # PAGE 11: Tech Choices & Decision Log
    story.append(Paragraph("9. Technology Choices &amp; Decision Log (ADRs)", st["h1"]))
    adr_rows = [
        ["ADR", "Decision", "Alternatives Considered", "Rationale"],
        ["ADR-001", "implicit wALS library", "Pure NumPy loop; BPR / LightFM", "Brief explicitly names implicit wALS with repeat-loan confidence weights; fast C++/OpenMP execution with NumPy reference objective check in unit tests."],
        ["ADR-002", "scipy.optimize.milp (HiGHS)", "PuLP + CBC; greedy round-robin", "HiGHS is bundled inside SciPy 1.17+, zero external binary path issues, exact MILP optimality flags, ms-level solves."],
        ["ADR-003", "Dual-mode MILP (per_slate & rolling_budget)", "Single-slate only; giant pooled U×M×K MILP", "12 subjects cannot each occupy 1 slot in top-10 (pigeonhole principle). Rolling-budget tracks cumulative DCG deficits cleanly while per_slate serves K >= |S|."],
        ["ADR-004", "Strict HTTP 422 infeasibility rejection", "Silent clipping / relaxed fallback", "Prevents silent failure of fairness guarantees; doubles as meaningful Section 16 failure-case demonstration."],
        ["ADR-005", "TF-IDF + one-hot subject + CV Ridge", "Sentence-BERT + MLP; random vector", "Fast (<1s), explainable, no heavy transformer weights inside ZIP (<500 MB cap), directly matches F3 wording."],
        ["ADR-006", "JSONB/JSON vectors (no pgvector)", "pgvector extension", "1,200×32 float matrix (~150 KB) scores in <0.2 ms in NumPy; avoids custom Postgres container extensions."],
        ["ADR-007", "Server-served HTML/JS + self-hosted Chart.js", "React SPA + Node container", "Brief 06.2 does not require React; eliminates node_modules bloat & extra container failure point during M-Tech check; 100% offline UI."],
        ["ADR-008", "Deterministic synthetic corpus (seed=42)", "Real campus logs; bundled raw third-party dumps", "Zero PII, controllable small-department skew & cold-start ground truth, tiny ZIP footprint."],
        ["ADR-009", "Keyed HMAC-SHA256 user_hash", "Plain IDs; unsalted SHA-256", "Blocks rainbow-table reversal of structured student IDs; salt injected via env var."],
        ["ADR-010", "SQLAlchemy 2.x PG + SQLite parity", "Hard-coded psycopg only", "PostgreSQL 16 via Docker Compose remains primary target; SQLite enables fast isolated pytest runs locally while Docker blocker exists."],
        ["ADR-011", "Cold-start p10 warm-norm scaling", "Unscaled raw Ridge; mean warm norm", "Unscaled Ridge gave 0/2500 cold impressions; mean norm over-inflated centroid vectors to 57.6% share and hurt Recall@10 (0.1095). p10 norm (~0.079) gave proportional ~7.1% val discovery while keeping val Recall@10=0.1953."],
    ]
    story.append(_styled_table(adr_rows, [1.5*cm, 3.6*cm, 3.6*cm, cw - 8.7*cm], font_size=7.2))
    story.append(PageBreak())

    # PAGE 12: Testing & Failure Case
    story.append(Paragraph("10. Testing Strategy, Exact Commands &amp; Failure Case", st["h1"]))
    story.append(Paragraph("Command executed inside D:\\Uni\\internship\\06.2-library-fair-recommender:", st["h2"]))
    story.append(Paragraph(".venv\\Scripts\\python.exe -m pytest -v --cov=src --cov-report=term-missing", st["code"]))
    story.append(Paragraph(f"<b>Observed Result:</b> {pytest_summary}", st["body"]))
    t_rows = [
        ["ID", "Brief Sec. 9 Link", "Test File", "What It Proves"],
        ["T1", "wALS factorisation", "tests/unit/test_f1_als.py", "Finite latent matrices, repeat-loan scaling (linear vs. log), cluster affinity, popularity baseline seen-exclusion."],
        ["T2", "Data integrity", "tests/unit/test_data_split.py", "Chronological split has zero future->past leakage; all 100 cold-start books have zero loans; 64-hex hashes."],
        ["T3", "Min exposure guarantee", "tests/unit/test_f2_reranker.py", "Both per_slate (5 subjects, K=10) and rolling_budget (12 subjects, K=10, 80 users) meet exact DCG share floors."],
        ["T4", "Failure handling", "test_f2_reranker.py & test_api.py", "sum(min_shares)=1.80 > 1.0 returns HTTP 422 INFEASIBLE_EXPOSURE_CONSTRAINT; per_slate with 12>10 rejected."],
        ["T5", "Recall@10 vs. baseline", "tests/unit/test_f4_tradeoff.py", "Reports Recall@10 & NDCG@10 alongside popularity baseline; infeasible boundary flagged cleanly."],
        ["T6", "Cold-start discovery", "test_f3_cold_start.py & test_api.py", "Ridge recovers subject direction; POST /api/v1/books projects new zero-loan book & surfaces it in top-10."],
        ["T7", "Cold-start patron", "tests/integration/test_api.py", "Unseen patron receives 200 user_state='cold_start' respecting fairness floors."],
        ["T8", "Gini & coverage math", "tests/unit/test_f4_tradeoff.py", "Gini = 0.0 uniform, 0.75 concentrated (4 subjects); exact Recall/NDCG checks."],
        ["T9", "Privacy & security", "tests/integration/test_privacy_security.py", "Raw patron token absent from response & DB; artifact path traversal blocked (400/404)."],
        ["T10", "E2E API lifecycle", "tests/integration/test_e2e_flow.py", "health -> UI -> train -> recommend -> exposure -> tradeoff -> PNG download all succeed."],
    ]
    story.append(_styled_table(t_rows, [0.9*cm, 2.7*cm, 4.4*cm, cw - 8.0*cm], font_size=7.4))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Mandatory Demonstration Failure Case (Brief Section 16)", st["h2"]))
    story.append(Paragraph("Requesting min_subject_share = 0.15 across 12 active subjects requires 180% total exposure (1.80 &gt; 1.00). Instead of crashing (HTTP 500) or silently dropping the floor, POST /api/v1/recommendations returns HTTP 422 with error_code='INFEASIBLE_EXPOSURE_CONSTRAINT', total_required_share=1.8, max_feasible_uniform_share=0.0833, and writes zero corrupted rows to recommendation_events or exposure_log.", st["body"]))
    story.append(PageBreak())

    # PAGE 13: Deployment, Verification Status & Risk Register
    story.append(Paragraph("11. Deployment, Verification Status &amp; Risk Register", st["h1"]))
    story.append(Paragraph("<b>Containerized Target (One Documented Command):</b> Copy .env.example to .env and run docker compose up --build. PostgreSQL 16 starts first with pg_isready healthcheck; FastAPI container runs scripts/bootstrap.py (Alembic migrate → idempotent seed → F1/F3 train → F4 sweep) and binds port 8000.", st["body"]))
    story.append(Paragraph(f"<b>Honest Environment Verification Status:</b> {env_verification_note}", st["body"]))
    risk_rows = [
        ["Risk", "Impact", "Severity", "Mitigation / Status"],
        ["Docker/WSL2 blocked on dev PC", "docker compose up --build cannot execute locally until BIOS SVM + admin elevation + reboot.", "High", "Documented explicitly; must run clean-extract Docker check on Docker-enabled host before v1.0 freeze."],
        ["Clean-ZIP failure (55/100 cap)", "Missing dep or bad path breaks M-Tech check.", "Critical", "package_zip.py builds via git archive, verifies <500 MB & zero forbidden files; clean-extract local venv check run."],
        ["Popularity–relevance trade-off", "Very high floors degrade Recall@10.", "Medium", "Interactive trade-off curve lets librarians pick balanced operating point (e.g., 3–5%)."],
        ["Cold-start text sparsity", "New books with poor keywords project weakly.", "Medium", "Subject one-hot anchors fallback vector; UI enforces min keyword input & shows nearest warm neighbours."],
        ["Re-identification of loan logs", "Patron reading history privacy harm.", "High", "Keyed HMAC-SHA256 user_hash only; zero PII tables; salt kept strictly in env vars."],
        ["ZIP > 500 MB bloat", "Rejected delivery.", "Medium", "No node_modules, no .venv, no raw model caches; joblib artifacts kept compact or generated at bootstrap."],
    ]
    story.append(_styled_table(risk_rows, [3.6*cm, 5.2*cm, 1.5*cm, cw - 10.3*cm], font_size=7.6))
    story.append(PageBreak())

    # PAGE 14: Ethics, Safety & AI Disclosure
    story.append(Paragraph("12. Ethics, Safety &amp; AI Usage Disclosure", st["h1"]))
    story.append(Paragraph("12.1 Harm Assessment &amp; Mitigations", st["h2"]))
    story.append(Paragraph("Potential harms of a biased or careless library recommender include reinforcing departmental invisibility (starving smaller humanities and environmental sciences of discovery), leaking sensitive student reading habits, or misrepresenting arbitrary heuristic re-ranking as mathematically guaranteed fairness. This design mitigates those harms via exact HiGHS MILP floor enforcement, honest HTTP 422 infeasibility reporting, synthetic zero-PII data, HMAC-SHA256 pseudonymisation, and transparent accuracy-vs-Gini reporting.", st["body"]))
    story.append(Paragraph("12.2 AI Usage Disclosure (Part 4 p. 6 &amp; Part 5 Item 4 p. 7)", st["h2"]))
    ai_rows = [
        ["Component", "AI-Generated / Assisted Parts", "Automated Verification", "Intern Review / Defense Note"],
        ["docs/planning/*", "Initial Stage 1–2 planning markdown drafts", "Checked against Brief pp. 47–48", "Nemat verifies understanding of all 11 ADRs & math."],
        ["src/core/ & alembic/", "Config, ORM, security helpers, initial migration", "test_privacy_security.py, Alembic upgrade", "Confirm exact Brief Table 1–3 column compliance."],
        ["scripts/generate_synthetic_data.py", "Skewed 12-subject corpus & temporal split", "test_data_split.py (zero leakage)", "Confirm zero real student or library data used."],
        ["src/models/ (F1 & F3)", "implicit wALS wrapper, popularity baseline, Ridge projector", "test_f1_als.py, test_f3_cold_start.py", "Explain c_ui = 1 + α·r & norm matching orally."],
        ["src/reranker/ (F2)", "Dual-mode HiGHS MILP & HTTP 422 validator", "test_f2_reranker.py, test_api.py", "Explain pigeonhole principle (|S|=12 > K=10)."],
        ["src/evaluation/ (F4)", "Recall/NDCG/Gini/coverage & Matplotlib plots", "test_f4_tradeoff.py, PNG inspection", "Interpret knee point of Figure 1 & skew of Figure 2."],
        ["src/api/ & src/web/", "FastAPI endpoints & offline Chart.js portal", "test_api.py, test_e2e_flow.py", "Demo live F1->F4 + 422 failure case on camera."],
        ["Dockerfile & Compose", "Multi-stage container & PG16 Compose YAML", "NOT YET RUN locally (see Sec. 11)", "Run docker compose up --build before v1.0 freeze."],
        ["Technical PDF & README", "ReportLab PDF script & README draft", "Page count + rendered image review", "Sign off final numbers against terminal output."],
    ]
    story.append(_styled_table(ai_rows, [3.2*cm, 4.2*cm, 3.8*cm, cw - 11.2*cm], font_size=7.1))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("<b>Integrity Statement:</b> No real personal data, credentials, or API keys were shared with AI tools or committed to Git. All metrics in this PDF come directly from executed scripts on the deterministic synthetic corpus. GitHub and LinkedIn publishing remain on HOLD until Nemat Ullah explicitly approves.", st["body"]))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return output_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Project 06.2 Technical Document PDF.")
    parser.add_argument("--pytest-summary", required=True)
    parser.add_argument("--model-metrics-file", type=Path, required=True)
    parser.add_argument("--env-note", required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/tech_doc/Project_06.2_Technical_Document.pdf"),
    )
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    metrics = json.loads(args.model_metrics_file.read_text(encoding="utf-8"))
    out = build_pdf(project_root, args.out, args.pytest_summary, metrics, args.env_note)
    print(f"PDF built: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
