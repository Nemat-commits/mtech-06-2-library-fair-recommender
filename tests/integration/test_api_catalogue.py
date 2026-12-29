"""T13: Catalogue, subjects, cold-start projection, and exposure-snapshot API contracts."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _train_small(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/train",
        json={"factors": 8, "regularization": 0.05, "alpha": 20.0, "iterations": 6, "seed": 42},
    )
    assert resp.status_code == 200


def test_books_listing_filters_and_pagination(api_client: TestClient) -> None:
    _train_small(api_client)

    page = api_client.get("/api/v1/books?limit=5&offset=0")
    assert page.status_code == 200
    body = page.json()
    assert body["total"] == 1200
    assert len(body["items"]) == 5
    assert body["limit"] == 5

    cold = api_client.get("/api/v1/books?cold_start_only=true&limit=200")
    assert cold.status_code == 200
    assert cold.json()["total"] == 100
    assert all(item["is_new_arrival"] for item in cold.json()["items"])

    by_subject = api_client.get("/api/v1/books?subject_code=BOT&limit=200")
    assert by_subject.status_code == 200
    assert by_subject.json()["total"] == 58 + 8  # 58 warm + 8 cold-start Botany books
    assert all(item["subject_code"] == "BOT" for item in by_subject.json()["items"])

    found = api_client.get("/api/v1/books?q=BK-CS-0001")
    assert found.status_code == 200
    assert any(item["book_id"] == "BK-CS-0001" for item in found.json()["items"])

    # Pydantic query bounds are enforced -> 422 on out-of-range pagination.
    assert api_client.get("/api/v1/books?limit=0").status_code == 422
    assert api_client.get("/api/v1/books?limit=999").status_code == 422
    assert api_client.get("/api/v1/books?offset=-1").status_code == 422


def test_create_book_validation_conflict_and_unknown_subject(api_client: TestClient) -> None:
    _train_small(api_client)

    ok = api_client.post(
        "/api/v1/books",
        json={
            "book_id": "BK-TEST-FIX-1",
            "title": "Test Cold Start Volume",
            "author_anon": "Author-TEST",
            "subject_code": "BOT",
            "keywords": "taxonomy, conservation, flora",
        },
    )
    assert ok.status_code == 201
    assert ok.json()["is_cold_start"] is True
    assert ok.json()["projected_factor_dim"] == 8

    dup = api_client.post(
        "/api/v1/books",
        json={
            "book_id": "BK-TEST-FIX-1",
            "title": "Duplicate Attempt",
            "author_anon": "Author-TEST",
            "subject_code": "BOT",
            "keywords": "taxonomy, conservation",
        },
    )
    assert dup.status_code == 409

    unknown = api_client.post(
        "/api/v1/books",
        json={
            "title": "Unknown Subject Volume",
            "author_anon": "Author-TEST",
            "subject_code": "NOPE",
            "keywords": "taxonomy, conservation",
        },
    )
    assert unknown.status_code == 404

    invalid = api_client.post(
        "/api/v1/books",
        json={
            "title": "x",  # min_length=2 violated
            "author_anon": "Author-TEST",
            "subject_code": "BOT",
            "keywords": "taxonomy",
        },
    )
    assert invalid.status_code == 422


def test_subjects_endpoint_shape(api_client: TestClient) -> None:
    resp = api_client.get("/api/v1/subjects")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["subjects"]) == 12
    assert body["total_loan_events"] > 0
    for s in body["subjects"]:
        assert s["department_tier"] in ("large", "medium", "small")
        assert 0.0 <= s["loan_share"] <= 1.0
        assert s["book_count"] > 0


def test_project_cold_start_and_exposure_snapshot(api_client: TestClient) -> None:
    _train_small(api_client)

    proj = api_client.post("/api/v1/books/project-cold-start")
    assert proj.status_code == 200
    body = proj.json()
    assert body["projected_count"] == 0  # all 1,200 books already projected by train
    assert body["val_cosine_sim"] > 0.0

    missing = api_client.get("/api/v1/exposure?run_id=does-not-exist")
    assert missing.status_code == 404

    snap = api_client.get("/api/v1/exposure")
    assert snap.status_code == 200
    snap_body = snap.json()
    assert snap_body["scope"].startswith("rolling_last_")
    assert len(snap_body["rows"]) == 12
    assert 0.0 <= snap_body["gini_exposure"] < 1.0


def test_models_latest_requires_completed_run(api_client: TestClient) -> None:
    resp = api_client.get("/api/v1/models/latest")
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "RESOURCE_NOT_FOUND"
