"""T11: Exposure-constraint validation guard edge cases (constraints.py)."""

from __future__ import annotations

import math

import pytest

from src.core.errors import InfeasibleExposureConstraintError
from src.reranker.constraints import (
    position_exposure_weights,
    resolve_subject_min_shares,
    validate_exposure_constraints,
)


def test_position_exposure_weights_dcg_values_and_top_k_guard() -> None:
    weights = position_exposure_weights(10)
    assert len(weights) == 10
    assert weights[0] == pytest.approx(1.0)  # 1 / log2(1 + 1)
    assert weights[1] == pytest.approx(1.0 / math.log2(3))
    assert weights[-1] == pytest.approx(1.0 / math.log2(11))
    assert float(weights.sum()) > 0.0
    with pytest.raises(ValueError):
        position_exposure_weights(0)


def test_resolve_subject_min_shares_rejects_empty_catalogue_and_unknown_floors() -> None:
    with pytest.raises(InfeasibleExposureConstraintError):
        resolve_subject_min_shares([], 0.04)

    shares = resolve_subject_min_shares(["CS", "BUS"], 0.04, subject_floors={"CS": 0.06})
    assert shares == {"CS": 0.06, "BUS": 0.04}

    with pytest.raises(InfeasibleExposureConstraintError) as exc_info:
        resolve_subject_min_shares(["CS", "BUS"], 0.04, subject_floors={"UNKNOWN": 0.1})
    assert exc_info.value.details["known_subjects"] == ["CS", "BUS"]


def test_validate_rejects_bad_mode_top_k_and_out_of_range_shares() -> None:
    shares = {"CS": 0.04}
    counts = {"CS": 5}
    with pytest.raises(InfeasibleExposureConstraintError):
        validate_exposure_constraints(shares, counts, top_k=10, mode="bogus_mode")
    with pytest.raises(InfeasibleExposureConstraintError):
        validate_exposure_constraints(shares, counts, top_k=0, mode="rolling_budget")
    with pytest.raises(InfeasibleExposureConstraintError) as exc_info:
        validate_exposure_constraints({"CS": -0.1}, counts, top_k=10, mode="rolling_budget")
    assert exc_info.value.details["invalid_shares"] == {"CS": -0.1}
    with pytest.raises(InfeasibleExposureConstraintError):
        validate_exposure_constraints({"CS": 1.5}, counts, top_k=10, mode="rolling_budget")


def test_validate_rejects_zero_candidate_subject_with_positive_floor() -> None:
    with pytest.raises(InfeasibleExposureConstraintError) as exc_info:
        validate_exposure_constraints(
            {"CS": 0.04, "BUS": 0.04},
            {"CS": 3, "BUS": 0},
            top_k=10,
            mode="rolling_budget",
        )
    assert exc_info.value.details["empty_subjects"] == ["BUS"]


def test_per_slate_rejects_exposure_demand_exceeding_candidate_capacity() -> None:
    # K=10 -> total_e = sum of DCG weights (~3.94). A subject demanding 0.5 * total_e
    # (~1.97) with only 1 candidate whose max position weight is 1.0 is infeasible.
    with pytest.raises(InfeasibleExposureConstraintError) as exc_info:
        validate_exposure_constraints(
            {"S01": 0.5},
            {"S01": 1},
            top_k=10,
            mode="per_slate",
        )
    assert exc_info.value.details["subject"] == "S01"


def test_zero_share_subjects_pass_validation() -> None:
    validate_exposure_constraints({"A": 0.0, "B": 0.0}, {"A": 1, "B": 1}, 10, "rolling_budget")
    validate_exposure_constraints({"A": 0.0}, {"A": 0}, 10, "per_slate")
