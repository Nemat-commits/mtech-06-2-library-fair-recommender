"""DCG position-exposure weights and strict constraint feasibility validation."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from src.core.errors import InfeasibleExposureConstraintError


def position_exposure_weights(top_k: int) -> np.ndarray:
    """Return DCG-style examination probabilities e_r = 1 / log2(r + 1) for r=1..K."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    return np.array([1.0 / math.log2(r + 1) for r in range(1, top_k + 1)], dtype=np.float64)


def resolve_subject_min_shares(
    active_subjects: list[str],
    min_subject_share: float,
    subject_floors: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Build normalized per-subject minimum exposure share dict."""
    if not active_subjects:
        raise InfeasibleExposureConstraintError("No active subjects exist in the catalogue.")
    floors = {subj: float(min_subject_share) for subj in active_subjects}
    if subject_floors:
        for subj, value in subject_floors.items():
            if subj not in floors:
                raise InfeasibleExposureConstraintError(
                    f"Unknown subject '{subj}' in subject_floors.",
                    details={"known_subjects": active_subjects},
                )
            floors[subj] = float(value)
    return floors


def validate_exposure_constraints(
    min_shares: Mapping[str, float],
    subject_candidate_counts: Mapping[str, int],
    top_k: int,
    mode: str,
) -> None:
    """Strictly reject mathematically impossible constraints (never drop silently)."""
    if top_k < 1:
        raise InfeasibleExposureConstraintError("top_k must be at least 1.")
    if mode not in ("per_slate", "rolling_budget"):
        raise InfeasibleExposureConstraintError(
            f"Unsupported re-ranking mode '{mode}'. Use 'per_slate' or 'rolling_budget'."
        )

    negative = {s: v for s, v in min_shares.items() if v < 0.0 or v > 1.0 or not math.isfinite(v)}
    if negative:
        raise InfeasibleExposureConstraintError(
            "All subject minimum exposure shares must be finite values in [0.0, 1.0].",
            details={"invalid_shares": negative},
        )

    total_required = float(sum(min_shares.values()))
    n_subjects = len(min_shares)
    if total_required > 1.0 + 1e-9:
        raise InfeasibleExposureConstraintError(
            f"Requested minimum exposure shares sum to {total_required:.3f}, exceeding 1.000 across {n_subjects} active subjects.",
            details={
                "active_subject_count": n_subjects,
                "total_required_share": round(total_required, 4),
                "max_feasible_uniform_share": round(1.0 / max(n_subjects, 1), 4),
            },
        )

    # Every subject with positive floor must have at least one available candidate book.
    empty_subjects = [s for s, req in min_shares.items() if req > 0.0 and subject_candidate_counts.get(s, 0) < 1]
    if empty_subjects:
        raise InfeasibleExposureConstraintError(
            f"Subjects with positive exposure floors have no candidate books: {', '.join(sorted(empty_subjects))}.",
            details={"empty_subjects": sorted(empty_subjects)},
        )

    if mode == "per_slate":
        weights = position_exposure_weights(top_k)
        total_e = float(np.sum(weights))
        positive_subjects = [s for s, req in min_shares.items() if req > 0.0]
        if len(positive_subjects) > top_k:
            raise InfeasibleExposureConstraintError(
                f"per_slate mode cannot give positive exposure to {len(positive_subjects)} subjects in top_k={top_k} slots. "
                "Use mode='rolling_budget' or increase top_k to at least the number of constrained subjects.",
                details={
                    "constrained_subjects": len(positive_subjects),
                    "top_k": top_k,
                    "suggested_mode": "rolling_budget",
                },
            )
        # Necessary minimum-slot count check using descending largest weights (optimistic bound).
        sorted_w = np.sort(weights)[::-1]
        min_slots_needed = 0
        for s, req in min_shares.items():
            if req <= 0.0:
                continue
            target_e = req * total_e
            if subject_candidate_counts.get(s, 0) * float(np.max(weights)) < target_e - 1e-9:
                raise InfeasibleExposureConstraintError(
                    f"Subject '{s}' requires exposure weight {target_e:.3f} which exceeds its available candidates.",
                    details={"subject": s, "required_exposure": round(target_e, 4)},
                )
            # Optimistic lower bound: how many largest remaining slots needed alone?
            cum = 0.0
            slots = 0
            for w in sorted_w:
                cum += float(w)
                slots += 1
                if cum >= target_e - 1e-9:
                    break
            min_slots_needed += slots
        if min_slots_needed > top_k:
            raise InfeasibleExposureConstraintError(
                f"per_slate integer constraints require at least {min_slots_needed} slots, exceeding top_k={top_k}.",
                details={"min_slots_needed": min_slots_needed, "top_k": top_k},
            )
