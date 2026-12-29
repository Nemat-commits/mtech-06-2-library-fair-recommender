"""Application configuration loaded strictly from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings with safe development defaults (no real secrets)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = Field(default="development")
    app_name: str = Field(default="Library Fair Recommender (Project 06.2)")
    app_version: str = Field(default="1.0.0")
    log_level: str = Field(default="INFO")

    database_url: str = Field(default="sqlite:///./data/library_fair_rec.db")
    user_hash_salt: str = Field(default="dev-salt")

    synthetic_data_dir: Path = Field(default=Path("data/synthetic"))
    artifacts_dir: Path = Field(default=Path("artifacts"))

    auto_bootstrap: bool = Field(default=False)
    random_seed: int = Field(default=42)

    default_als_factors: int = Field(default=32, ge=4, le=256)
    default_als_regularization: float = Field(default=0.05, gt=0.0)
    default_als_alpha: float = Field(default=20.0, gt=0.0)
    default_als_iterations: int = Field(default=20, ge=1, le=100)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
