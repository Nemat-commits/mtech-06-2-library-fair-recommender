"""Idempotent database loader for synthetic library CSV files."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.db_models import Book, LoanAnon, Subject


def seed_database_from_csv(session: Session, data_dir: Path) -> dict[str, int]:
    """Load subjects.csv, books.csv, and loans_anon.csv into an empty database."""
    existing_subjects = int(session.scalar(select(func.count(Subject.id))) or 0)
    if existing_subjects > 0:
        return {
            "subjects": existing_subjects,
            "books": int(session.scalar(select(func.count(Book.book_id))) or 0),
            "loans": int(session.scalar(select(func.count()).select_from(LoanAnon)) or 0),
            "already_seeded": 1,
        }

    subjects_path = data_dir / "subjects.csv"
    books_path = data_dir / "books.csv"
    loans_path = data_dir / "loans_anon.csv"
    if not (subjects_path.exists() and books_path.exists() and loans_path.exists()):
        raise FileNotFoundError(
            f"Synthetic dataset files missing under {data_dir}. Run scripts/generate_synthetic_data.py first."
        )

    code_to_id: dict[str, int] = {}
    with subjects_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            subj = Subject(
                code=row["code"],
                name=row["name"],
                department_tier=row["department_tier"],
                default_min_share=float(row["default_min_share"]),
            )
            session.add(subj)
            session.flush()
            code_to_id[subj.code] = subj.id

    book_rows: list[Book] = []
    with books_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            book_rows.append(
                Book(
                    book_id=row["book_id"],
                    title=row["title"],
                    author_anon=row["author_anon"],
                    subject_id=code_to_id[row["subject_code"]],
                    keywords=row["keywords"],
                    description=row["description"],
                    publication_year=int(row["publication_year"]) if row["publication_year"] else None,
                    is_new_arrival=bool(int(row["is_new_arrival"])),
                )
            )
    session.add_all(book_rows)
    session.flush()

    loan_rows: list[LoanAnon] = []
    with loans_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            loan_rows.append(
                LoanAnon(
                    user_hash=row["user_hash"],
                    book_id=row["book_id"],
                    count=int(row["count"]),
                    last_loan=datetime.fromisoformat(row["last_loan"]),
                    split=row["split"],
                )
            )
    session.add_all(loan_rows)
    session.commit()

    return {
        "subjects": len(code_to_id),
        "books": len(book_rows),
        "loans": len(loan_rows),
        "already_seeded": 0,
    }
