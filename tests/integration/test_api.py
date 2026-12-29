"""T4, T6, T7: API integration tests covering HTTP contracts, 422 failure case, and cold-start users/books."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_recommendations_require_trained_model(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/recommendations",
        json={"patron_token": "untrained-test", "top_k": 10, "min_subject_share": 0.04},
    )
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "MODEL_NOT_READY"


def test_infeasible_constraint_returns_422_and_cold_start_book_surfaces(api_client: TestClient) -> None:
    tr = api_client.post(
        "/api/v1/train",
        json={"factors": 16, "regularization": 0.05, "alpha": 20.0, "iterations": 12, "seed": 42},
    )
    assert tr.status_code == 200
    # At least the 100 declared new arrivals (plus any tail books with zero train loans in the 220-user mini corpus)
    assert tr.json()["cold_books_projected"] >= 100
    assert tr.json()["warm_books"] + tr.json()["cold_books_projected"] == 1200

    # Failure case (Section 16): 12 * 0.15 = 1.80 > 1.00 -> HTTP 422, zero corrupted state.
    bad = api_client.post(
        "/api/v1/recommendations",
        json={"patron_token": "demo-fail-user", "top_k": 10, "min_subject_share": 0.15},
    )
    assert bad.status_code == 422
    assert bad.json()["error_code"] == "INFEASIBLE_EXPOSURE_CONSTRAINT"
    assert bad.json()["details"]["total_required_share"] == 1.8

    # Cold-start user receives 200 with user_state == 'cold_start'.
    cold_user = api_client.post(
        "/api/v1/recommendations",
        json={"patron_token": "brand-new-patron-xyz", "top_k": 10, "min_subject_share": 0.04},
    )
    assert cold_user.status_code == 200
    assert cold_user.json()["user_state"] == "cold_start"
    assert len(cold_user.json()["items"]) == 10

    # Add brand-new book with zero loans (F3) and verify immediate projection.
    created = api_client.post(
        "/api/v1/books",
        json={
            "title": "New Rare Ethnobotany Field Atlas",
            "author_anon": "Author-TEST-NEW",
            "subject_code": "BOT",
            "keywords": "ethnobotany, himalayan flora, taxonomy, conservation",
            "description": "Brand-new cold-start Botany monograph.",
        },
    )
    assert created.status_code == 201
    new_book_id = created.json()["book_id"]
    assert created.json()["is_cold_start"] is True
    assert created.json()["projected_factor_dim"] == 16

    # Confirm the cold-start book appears in catalogue with factor vector and can be recommended.
    cat = api_client.get(f"/api/v1/books?q={new_book_id}")
    assert cat.status_code == 200
    assert cat.json()["items"][0]["has_factor_vector"] is True

    # Force a high BOT floor and verify cold-start projection participates cleanly in recommendations.
    rec_bot = api_client.post(
        "/api/v1/recommendations",
        json={
            "patron_token": "bot-reader",
            "top_k": 10,
            "mode": "rolling_budget",
            "min_subject_share": 0.0,
            "subject_floors": {"BOT": 0.6},
            "cold_start_boost": 0.8,
        },
    )
    assert rec_bot.status_code == 200
    rec_ids = {it["book_id"] for it in rec_bot.json()["items"]}
    assert any(it["is_cold_start"] for it in rec_bot.json()["items"]), f"Expected cold-start book in {rec_ids}"
