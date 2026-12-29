"""T6: Content-based cold-start projector unit tests."""

from __future__ import annotations

import numpy as np

from src.models.cold_start import fit_cold_start_projector


def test_cold_start_projector_recovers_subject_direction() -> None:
    rng = np.random.default_rng(7)
    warm_items: list[dict[str, str]] = []
    warm_factors: list[np.ndarray] = []

    centers = {
        "CS": np.array([2.0, 0.0, 0.0, 0.0]),
        "BOT": np.array([0.0, 2.0, 0.0, 0.0]),
        "ART": np.array([0.0, 0.0, 2.0, 0.0]),
    }
    kw_by_subj = {
        "CS": "algorithms python machine learning databases",
        "BOT": "plant physiology taxonomy conservation flora",
        "ART": "painting sculpture architecture museum calligraphy",
    }
    for subj, center in centers.items():
        for i in range(15):
            warm_items.append(
                {
                    "book_id": f"{subj}-{i}",
                    "title": f"{subj} Study {i}",
                    "subject_code": subj,
                    "subject_name": subj,
                    "keywords": kw_by_subj[subj],
                    "description": f"Monograph on {kw_by_subj[subj]}",
                }
            )
            warm_factors.append(center + rng.normal(0.0, 0.15, size=4))

    projector = fit_cold_start_projector(warm_items, np.array(warm_factors), seed=42)
    assert projector.val_cosine_sim > 0.85
    assert np.isfinite(projector.val_rmse)

    new_books = [
        {
            "book_id": "NEW-BOT-1",
            "title": "Alpine Flora Conservation",
            "subject_code": "BOT",
            "subject_name": "Botany",
            "keywords": "flora conservation taxonomy plant",
            "description": "New botany arrival.",
        }
    ]
    vec = projector.project(new_books)[0]
    assert vec.shape == (4,)
    assert np.all(np.isfinite(vec))
    # Projected vector must align closest with BOT center.
    cos_bot = float(vec @ centers["BOT"] / (np.linalg.norm(vec) * np.linalg.norm(centers["BOT"])))
    cos_cs = float(vec @ centers["CS"] / (np.linalg.norm(vec) * np.linalg.norm(centers["CS"])))
    assert cos_bot > cos_cs
