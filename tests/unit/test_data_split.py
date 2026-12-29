"""T2: Temporal split leakage guard and cold-start isolation checks."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def test_temporal_split_no_leakage_and_cold_books_unborrowed(mini_corpus_dir: Path) -> None:
    with (mini_corpus_dir / "books.csv").open("r", encoding="utf-8") as fh:
        books = list(csv.DictReader(fh))
    cold_ids = {b["book_id"] for b in books if int(b["is_new_arrival"]) == 1}
    assert len(cold_ids) == 100

    by_user_split: dict[str, dict[str, list[datetime]]] = defaultdict(lambda: defaultdict(list))
    with (mini_corpus_dir / "loans_anon.csv").open("r", encoding="utf-8") as fh:
        loans = list(csv.DictReader(fh))

    assert len(loans) > 1000
    for row in loans:
        assert row["book_id"] not in cold_ids, "Cold-start book must have zero historical loans."
        assert len(row["user_hash"]) == 64
        assert all(ch in "0123456789abcdef" for ch in row["user_hash"])
        assert int(row["count"]) >= 1
        by_user_split[row["user_hash"]][row["split"]].append(datetime.fromisoformat(row["last_loan"]))

    for user_hash, splits in by_user_split.items():
        if splits["train"] and splits["val"]:
            assert max(splits["train"]) <= min(splits["val"]), f"Train->Val leakage for {user_hash}"
        if splits["val"] and splits["test"]:
            assert max(splits["val"]) <= min(splits["test"]), f"Val->Test leakage for {user_hash}"
        if splits["train"] and splits["test"]:
            assert max(splits["train"]) <= min(splits["test"]), f"Train->Test leakage for {user_hash}"
