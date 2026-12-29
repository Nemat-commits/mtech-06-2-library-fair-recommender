"""Shared pytest fixtures using isolated temporary SQLite databases and deterministic mini corpus."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.generate_synthetic_data import generate_corpus
from src.api.main import create_app
from src.core.config import Settings
from src.core.db import Base, build_engine, create_session_factory
from src.services.data_loader import seed_database_from_csv


@pytest.fixture(scope="session")
def mini_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("mini_corpus")
    generate_corpus(output_dir=out, seed=42, num_users=220, salt="pytest-salt-only")
    return out


@pytest.fixture()
def app_settings(tmp_path: Path, mini_corpus_dir: Path) -> Settings:
    db_path = tmp_path / "test_librec.db"
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    return Settings(
        app_env="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        user_hash_salt="pytest-salt-only",
        synthetic_data_dir=mini_corpus_dir,
        artifacts_dir=artifacts,
        auto_bootstrap=False,
        random_seed=42,
    )


@pytest.fixture()
def db_session(app_settings: Settings):
    engine = build_engine(app_settings.database_url)
    Base.metadata.create_all(bind=engine)
    factory = create_session_factory(engine)
    with factory() as session:
        seed_database_from_csv(session, app_settings.synthetic_data_dir)
        yield session
    engine.dispose()


@pytest.fixture()
def api_client(app_settings: Settings) -> TestClient:
    app = create_app(settings=app_settings, init_schema=True)
    Base.metadata.create_all(bind=app.state.engine)
    with app.state.session_factory() as session:
        seed_database_from_csv(session, app_settings.synthetic_data_dir)
    with TestClient(app) as client:
        yield client
