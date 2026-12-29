"""T10: Full end-to-end API flow across health -> train -> recommend -> cold-start -> exposure -> tradeoff."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_e2e_flow(api_client: TestClient) -> None:
    h = api_client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["db_connected"] is True
    assert h.json()["books_count"] == 1200

    ui = api_client.get("/")
    assert ui.status_code == 200
    assert "Library Fair Recommender" in ui.text

    tr = api_client.post(
        "/api/v1/train",
        json={"factors": 16, "regularization": 0.05, "alpha": 20.0, "iterations": 10, "seed": 42},
    )
    assert tr.status_code == 200
    assert tr.json()["test_recall_at_10"] >= 0.0
    assert tr.json()["popularity_recall_at_10"] >= 0.0

    patrons = api_client.get("/api/v1/sample-patrons").json()["patrons"]
    assert len(patrons) >= 1
    rec = api_client.post(
        "/api/v1/recommendations",
        json={"user_hash": patrons[0]["user_hash"], "top_k": 10, "min_subject_share": 0.04},
    )
    assert rec.status_code == 200
    run_id = rec.json()["run_id"]
    assert rec.json()["solver_status"] == "OPTIMAL"

    exp = api_client.get(f"/api/v1/exposure?run_id={run_id}")
    assert exp.status_code == 200
    assert len(exp.json()["rows"]) == 12

    ev = api_client.post(
        "/api/v1/evaluation/tradeoff",
        json={"min_shares": [0.0, 0.04, 0.12], "top_k": 10, "eval_users": 30, "seed": 42},
    )
    assert ev.status_code == 200
    pts = ev.json()["points"]
    assert len(pts) == 3
    assert pts[1]["feasible"] is True
    assert pts[1]["min_observed_share"] >= 0.04 - 1e-6
    assert pts[2]["feasible"] is False

    png = api_client.get("/api/v1/evaluation/artifacts/tradeoff_curve.png")
    assert png.status_code == 200
    assert png.headers["content-type"].startswith("image/png")
