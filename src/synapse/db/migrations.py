"""Programmatic Alembic helpers."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def alembic_config(db_url: str | None = None) -> Config:
    """Return an Alembic config pointing at the project migrations."""
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    if db_url is not None:
        config.attributes["db_url"] = db_url
    return config


def _ensure_sqlite_parent(db_url: str) -> None:
    prefix = "sqlite:///"
    if db_url.startswith(prefix) and ":memory:" not in db_url:
        db_path = Path(db_url.removeprefix(prefix))
        db_path.parent.mkdir(parents=True, exist_ok=True)


def run_migrations(db_url: str, revision: str = "head") -> None:
    """Upgrade the database at ``db_url`` to ``revision``."""
    _ensure_sqlite_parent(db_url)
    command.upgrade(alembic_config(db_url), revision)
