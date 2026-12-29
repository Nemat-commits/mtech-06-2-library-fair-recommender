"""T12: Privacy helpers, artifact allowlist, and ranking-metric edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.errors import InvalidRequestError
from src.core.security import (
    ALLOWED_ARTIFACTS,
    hash_patron_token,
    resolve_user_hash,
    safe_artifact_path,
)
from src.evaluation.metrics import (
    gini_coefficient,
    item_coverage,
    min_observed_share,
    ndcg_at_k,
    recall_at_k,
    subject_coverage,
)

SALT = "pytest-salt"


def test_hash_patron_token_rejects_empty_and_is_deterministic() -> None:
    with pytest.raises(InvalidRequestError):
        hash_patron_token("   ", SALT)
    a = hash_patron_token("PATRON-1", SALT)
    b = hash_patron_token("PATRON-1", SALT)
    assert a == b and len(a) == 64 and all(ch in "0123456789abcdef" for ch in a)
    assert hash_patron_token("PATRON-2", SALT) != a


def test_resolve_user_hash_modes_and_rejections() -> None:
    digest = hash_patron_token("PATRON-1", SALT)
    # Valid pre-hashed digest accepted (case-insensitive, normalised to lowercase).
    assert resolve_user_hash(digest.upper(), None, SALT) == digest
    # Raw token hashed with the salt.
    assert resolve_user_hash(None, "PATRON-1", SALT) == digest
    # Malformed digest rejected.
    with pytest.raises(InvalidRequestError):
        resolve_user_hash("not-a-hex-digest", None, SALT)
    with pytest.raises(InvalidRequestError):
        resolve_user_hash("a" * 63, None, SALT)
    # Neither identifier provided.
    with pytest.raises(InvalidRequestError):
        resolve_user_hash(None, None, SALT)
    with pytest.raises(InvalidRequestError):
        resolve_user_hash("", "  ", SALT)


def test_safe_artifact_path_allowlist_only(tmp_path: Path) -> None:
    ok = safe_artifact_path(tmp_path, "tradeoff_curve.png")
    assert ok == (tmp_path / "tradeoff_curve.png").resolve()
    assert set(ALLOWED_ARTIFACTS) == {
        "tradeoff_curve.png",
        "subject_skew.png",
        "tradeoff_results.csv",
        "tradeoff_results.json",
    }
    for bad in ("../secrets.env", "sub/dir/file.png", "config.py", "tradeoff_results.json.bak", "..%2F.env"):
        with pytest.raises(InvalidRequestError):
            safe_artifact_path(tmp_path, bad)


def test_ranking_metric_edge_cases() -> None:
    # Empty relevance or non-positive k -> 0.0 rather than a crash.
    assert recall_at_k([], set(), k=10) == 0.0
    assert recall_at_k(["a"], set(), k=10) == 0.0
    assert recall_at_k(["a"], {"a"}, k=0) == 0.0
    assert ndcg_at_k([], set(), k=10) == 0.0
    assert ndcg_at_k(["a"], set(), k=10) == 0.0
    assert ndcg_at_k(["a"], {"a"}, k=0) == 0.0
    # Irrelevant items never contribute to DCG.
    assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0
    # Identical exposure -> Gini 0; negative exposure rejected.
    assert gini_coefficient([]) == 0.0
    assert gini_coefficient([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        gini_coefficient([1.0, -1.0])
    assert subject_coverage({}, []) == 0.0
    assert subject_coverage({"CS": 0.0}, ["CS"]) == 0.0
    assert item_coverage([], 0) == 0.0
    assert min_observed_share({}, []) == 0.0
    assert min_observed_share({"A": 0.02, "B": 0.05}, ["A", "B", "C"]) == pytest.approx(0.0)
