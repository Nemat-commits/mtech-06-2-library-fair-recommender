"""T9: Privacy pseudonymisation, path traversal prevention, and raw token non-persistence."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select

from src.core.db_models import RecommendationEvent
from src.core.security import hash_patron_token


def test_raw_patron_token_not_persisted_and_path_traversal_blocked(api_client: TestClient) -> None:
    secret_token = "STUDENT-0001"
    api_client.post(
        "/api/v1/train",
        json={"factors": 8, "iterations": 6, "seed": 42},
    )
    resp = api_client.post(
        "/api/v1/recommendations",
        json={"patron_token": secret_token, "top_k": 10, "min_subject_share": 0.04},
    )
    assert resp.status_code == 200
    expected_hash = hash_patron_token(secret_token, api_client.app.state.settings.user_hash_salt)
    assert resp.json()["user_hash"] == expected_hash
    assert secret_token not in resp.text

    with api_client.app.state.session_factory() as db:
        hashes = set(db.scalars(select(RecommendationEvent.user_hash)).all())
    assert expected_hash in hashes
    assert secret_token not in hashes

    # Path traversal blocked by allowlist guard
    trav = api_client.get("/api/v1/evaluation/artifacts/..%2F..%2F.env")
    assert trav.status_code in (400, 404)
    bad_file = api_client.get("/api/v1/evaluation/artifacts/config.py")
    assert bad_file.status_code == 400
