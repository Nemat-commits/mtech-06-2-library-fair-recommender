"""Deterministic synthetic university library dataset generator (zero PII).

Generates 12 subjects across 3 funding tiers (large/medium/small), 1,200 books
(1,100 warm + 100 cold-start new arrivals), 2,500 HMAC-SHA256 hashed patrons,
and ~35k-45k repeat-weighted implicit loan records with a leakage-free temporal split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.security import hash_patron_token  # noqa: E402

SUBJECT_SPECS = [
    # (code, name, tier, warm_books, cold_books, affinity_weight, keywords_pool)
    (
        "CS",
        "Computer Science",
        "large",
        165,
        10,
        0.21,
        ["algorithms", "machine learning", "distributed systems", "databases", "compilers", "neural networks", "operating systems", "cybersecurity", "graphs", "python"],
    ),
    (
        "BUS",
        "Business Administration",
        "large",
        150,
        9,
        0.18,
        ["strategy", "supply chain", "accounting", "leadership", "entrepreneurship", "marketing analytics", "finance", "operations", "governance", "pricing"],
    ),
    (
        "EE",
        "Electrical Engineering",
        "large",
        140,
        9,
        0.16,
        ["circuits", "signal processing", "control systems", "power grids", "embedded hardware", "rf antennas", "semiconductors", "photonics", "robotics", "vlsi"],
    ),
    (
        "PHY",
        "Physics",
        "medium",
        95,
        8,
        0.09,
        ["quantum mechanics", "thermodynamics", "optics", "electromagnetism", "solid state", "astrophysics", "relativity", "statistical physics", "plasma", "acoustics"],
    ),
    (
        "ECO",
        "Economics",
        "medium",
        95,
        8,
        0.085,
        ["macroeconomics", "econometrics", "game theory", "monetary policy", "development economics", "trade", "labor markets", "fiscal policy", "microeconomics", "welfare"],
    ),
    (
        "PSY",
        "Psychology",
        "medium",
        90,
        8,
        0.075,
        ["cognitive science", "behavioral bias", "developmental psychology", "memory", "social norms", "clinical methods", "neuropsychology", "perception", "psychometrics", "learning"],
    ),
    (
        "ENG",
        "English Literature",
        "medium",
        85,
        8,
        0.07,
        ["modernism", "postcolonial fiction", "literary criticism", "drama", "poetry", "narrative theory", "victorian prose", "rhetoric", "translation", "world literature"],
    ),
    (
        "URD",
        "Urdu Classics",
        "small",
        60,
        8,
        0.032,
        ["ghazal", "classical poetry", "dastan", "iqbal studies", "progressive prose", "urdu grammar", "literary history", "criticism", "sufism", "regional heritage"],
    ),
    (
        "BOT",
        "Botany",
        "small",
        58,
        8,
        0.028,
        ["plant physiology", "taxonomy", "ethnobotany", "mycology", "photosynthesis", "himalayan flora", "ecology", "bryophytes", "seed biology", "conservation"],
    ),
    (
        "ENV",
        "Environmental Law",
        "small",
        56,
        8,
        0.026,
        ["climate treaties", "water rights", "pollution regulation", "biodiversity policy", "environmental impact", "sustainable forestry", "energy law", "carbon markets", "compliance", "waste law"],
    ),
    (
        "ART",
        "Art History",
        "small",
        54,
        8,
        0.024,
        ["miniature painting", "architecture", "modern sculpture", "renaissance studies", "calligraphy", "museum curation", "visual culture", "textile arts", "ceramics", "iconography"],
    ),
    (
        "LIS",
        "Library Science",
        "small",
        52,
        8,
        0.020,
        ["cataloguing", "metadata schemas", "information retrieval", "digital archiving", "bibliometrics", "classification", "open access", "preservation", "knowledge organization", "reference services"],
    ),
]

TITLE_PREFIXES = [
    "Foundations of",
    "Applied",
    "Modern",
    "Introduction to",
    "Principles of",
    "Contemporary",
    "Selected Readings in",
    "Methods in",
    "Handbook of",
    "Perspectives on",
    "Analytical",
    "Field Guide to",
    "Studies in",
    "Critical Essays on",
]


def generate_corpus(
    output_dir: Path,
    seed: int = 42,
    num_users: int = 2500,
    salt: str | None = None,
) -> dict[str, int | float | str]:
    """Generate deterministic CSV/JSON files for subjects, books, and loans_anon."""
    rng = np.random.default_rng(seed)
    hash_salt = salt or os.getenv("USER_HASH_SALT", "dev-salt")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Subjects
    subjects: list[dict[str, object]] = []
    for idx, (code, name, tier, _w, _c, _aw, _kw) in enumerate(SUBJECT_SPECS, start=1):
        subjects.append(
            {
                "id": idx,
                "code": code,
                "name": name,
                "department_tier": tier,
                "default_min_share": 0.04,
            }
        )

    # 2. Books (1,100 warm + 100 cold-start new arrivals = 1,200 total)
    books: list[dict[str, object]] = []
    warm_books_by_subject: dict[str, list[str]] = {}
    book_popularity_by_subject: dict[str, np.ndarray] = {}

    book_counter = 1
    for code, name, _tier, warm_count, cold_count, _aw, kw_pool in SUBJECT_SPECS:
        warm_ids: list[str] = []
        for is_cold, count in ((False, warm_count), (True, cold_count)):
            for j in range(count):
                book_id = f"BK-{code}-{book_counter:04d}"
                book_counter += 1
                chosen_kw = rng.choice(kw_pool, size=4, replace=False).tolist()
                prefix = TITLE_PREFIXES[int(rng.integers(0, len(TITLE_PREFIXES)))]
                edition_tag = f"Vol. {(j % 5) + 1}" if (j % 4 == 0) else f"Series {(j % 7) + 1}"
                title = f"{prefix} {chosen_kw[0].title()} and {chosen_kw[1].title()} ({edition_tag})"
                author_anon = f"Author-{code}-{((j * 3 + 1) % 60) + 1:03d}"
                pub_year = int(rng.integers(2024, 2027) if is_cold else rng.integers(2005, 2025))
                description = (
                    f"{name} monograph covering {', '.join(chosen_kw)} for undergraduate and graduate research."
                )
                books.append(
                    {
                        "book_id": book_id,
                        "title": title,
                        "author_anon": author_anon,
                        "subject_code": code,
                        "keywords": ", ".join(chosen_kw),
                        "description": description,
                        "publication_year": pub_year,
                        "is_new_arrival": int(is_cold),
                    }
                )
                if not is_cold:
                    warm_ids.append(book_id)
        warm_books_by_subject[code] = warm_ids
        # Strong Zipf-like popularity skew inside each subject to mirror real library borrowing.
        ranks = np.arange(1, len(warm_ids) + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, 0.92)
        weights = rng.permutation(weights)
        book_popularity_by_subject[code] = weights / weights.sum()

    subject_codes = [s[0] for s in SUBJECT_SPECS]
    affinity_probs = np.array([s[5] for s in SUBJECT_SPECS], dtype=np.float64)
    affinity_probs = affinity_probs / affinity_probs.sum()

    # Base date span: 18 months ending 2026-12-01 UTC
    end_ts = datetime(2026, 12, 1, tzinfo=timezone.utc)
    span_seconds = int(540 * 86400)

    # 3. Anonymised patrons & implicit loans with repeat counts
    loans_rows: list[dict[str, object]] = []
    seen_users_split = {"train": 0, "val": 0, "test": 0}
    subject_loan_totals: dict[str, int] = {code: 0 for code in subject_codes}

    for u in range(1, num_users + 1):
        user_hash = hash_patron_token(f"SYN-PATRON-{u:05d}", hash_salt)
        primary_idx = int(rng.choice(len(subject_codes), p=affinity_probs))
        # Add 1-2 secondary subjects so collaborative filtering learns interdisciplinary ties.
        secondary_count = int(rng.choice([1, 2], p=[0.6, 0.4]))
        other_indices = [i for i in range(len(subject_codes)) if i != primary_idx]
        other_probs = affinity_probs[other_indices]
        other_probs = other_probs / other_probs.sum()
        secondary_indices = rng.choice(other_indices, size=secondary_count, replace=False, p=other_probs).tolist()

        # Total distinct books borrowed per patron (mean ~15 -> ~37k-40k rows).
        n_books = int(np.clip(rng.negative_binomial(n=6, p=0.29) + 3, 3, 42))

        user_books: dict[str, tuple[int, datetime]] = {}
        # Build per-user subject sampling distribution.
        u_subj_probs = np.zeros(len(subject_codes), dtype=np.float64)
        u_subj_probs[primary_idx] = 0.68
        for s_idx in secondary_indices:
            u_subj_probs[s_idx] = 0.24 / len(secondary_indices)
        # Small exploration noise across remaining subjects.
        remaining = [i for i in range(len(subject_codes)) if u_subj_probs[i] == 0.0]
        for r_idx in remaining:
            u_subj_probs[r_idx] = 0.08 / len(remaining)
        u_subj_probs /= u_subj_probs.sum()

        attempts = 0
        while len(user_books) < n_books and attempts < n_books * 6:
            attempts += 1
            s_idx = int(rng.choice(len(subject_codes), p=u_subj_probs))
            code = subject_codes[s_idx]
            warm_ids = warm_books_by_subject[code]
            b_idx = int(rng.choice(len(warm_ids), p=book_popularity_by_subject[code]))
            book_id = warm_ids[b_idx]
            if book_id in user_books:
                prev_cnt, prev_dt = user_books[book_id]
                new_dt = prev_dt + timedelta(days=int(rng.integers(3, 45)))
                if new_dt > end_ts:
                    new_dt = end_ts
                user_books[book_id] = (min(prev_cnt + 1, 8), new_dt)
                continue
            repeat_count = int(np.clip(rng.geometric(p=0.58), 1, 6))
            offset_sec = int(rng.integers(0, span_seconds))
            last_loan = end_ts - timedelta(seconds=offset_sec)
            user_books[book_id] = (repeat_count, last_loan)
            subject_loan_totals[code] += repeat_count

        # Temporal per-user split: oldest 75% train, middle 10% val, newest 15% test (no leakage).
        ordered = sorted(user_books.items(), key=lambda kv: (kv[1][1], kv[0]))
        total_u = len(ordered)
        if total_u >= 5:
            n_test = max(1, int(round(total_u * 0.15)))
            n_val = max(1, int(round(total_u * 0.10)))
            n_train = total_u - n_val - n_test
            if n_train < 2:
                n_train = total_u - 2
                n_val = 1
                n_test = 1
        elif total_u >= 3:
            n_train = total_u - 1
            n_val = 0
            n_test = 1
        else:
            n_train = total_u
            n_val = 0
            n_test = 0

        for idx_pos, (book_id, (cnt, dt)) in enumerate(ordered):
            if idx_pos < n_train:
                split = "train"
            elif idx_pos < n_train + n_val:
                split = "val"
            else:
                split = "test"
            seen_users_split[split] += 1
            loans_rows.append(
                {
                    "user_hash": user_hash,
                    "book_id": book_id,
                    "count": cnt,
                    "last_loan": dt.isoformat(),
                    "split": split,
                }
            )

    # Write CSV files
    _write_csv(output_dir / "subjects.csv", ["id", "code", "name", "department_tier", "default_min_share"], subjects)
    _write_csv(
        output_dir / "books.csv",
        ["book_id", "title", "author_anon", "subject_code", "keywords", "description", "publication_year", "is_new_arrival"],
        books,
    )
    _write_csv(
        output_dir / "loans_anon.csv",
        ["user_hash", "book_id", "count", "last_loan", "split"],
        loans_rows,
    )

    total_events = sum(subject_loan_totals.values())
    subject_shares = {code: round(val / max(total_events, 1), 4) for code, val in subject_loan_totals.items()}
    summary = {
        "seed": seed,
        "subjects": len(subjects),
        "books_total": len(books),
        "books_warm": sum(1 for b in books if b["is_new_arrival"] == 0),
        "books_cold_start": sum(1 for b in books if b["is_new_arrival"] == 1),
        "patrons_hashed": num_users,
        "loan_rows": len(loans_rows),
        "total_loan_events": total_events,
        "split_counts": seen_users_split,
        "subject_loan_shares": subject_shares,
        "privacy_note": "100% synthetic data; user_hash is keyed HMAC-SHA256; zero real student or library data.",
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic library loan corpus (Project 06.2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--users", type=int, default=2500)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    summary = generate_corpus(output_dir=args.out, seed=args.seed, num_users=args.users)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
