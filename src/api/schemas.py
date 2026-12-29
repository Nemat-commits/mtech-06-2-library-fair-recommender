"""Pydantic v2 request and response contracts matching 04_interface_list.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CreateBookRequest(BaseModel):
    book_id: str | None = Field(default=None, max_length=32)
    title: str = Field(min_length=2, max_length=255)
    author_anon: str = Field(min_length=2, max_length=120)
    subject_code: str = Field(min_length=2, max_length=24)
    keywords: str = Field(min_length=2, max_length=600)
    description: str = Field(default="", max_length=1500)
    publication_year: int | None = Field(default=2026, ge=1800, le=2030)


class TrainRequest(BaseModel):
    factors: int = Field(default=32, ge=4, le=128)
    regularization: float = Field(default=0.05, gt=0.0, le=10.0)
    alpha: float = Field(default=20.0, gt=0.0, le=200.0)
    iterations: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=100000)
    confidence_mode: Literal["linear", "log"] = "linear"


class RecommendationRequest(BaseModel):
    user_hash: str | None = Field(default=None, max_length=64)
    patron_token: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Literal["rolling_budget", "per_slate"] = "rolling_budget"
    min_subject_share: float = Field(default=0.04, ge=0.0, le=1.0)
    subject_floors: dict[str, float] | None = None
    exclude_seen: bool = True
    compare_unconstrained: bool = True
    cold_start_boost: float = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _require_patron_identifier(self) -> RecommendationRequest:
        if not (self.user_hash and self.user_hash.strip()) and not (
            self.patron_token and self.patron_token.strip()
        ):
            raise ValueError("Provide either user_hash or patron_token.")
        return self


class TradeoffRequest(BaseModel):
    min_shares: list[float] | None = None
    top_k: int = Field(default=10, ge=1, le=30)
    eval_users: int = Field(default=250, ge=10, le=2000)
    seed: int = Field(default=42, ge=0, le=100000)
