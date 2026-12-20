"""Fixtures for dashboard service tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine

from synapse.db.engine import create_db_engine
from synapse.db.migrations import run_migrations


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    url = f"sqlite:///{tmp_path / 'dashboard.db'}"
    run_migrations(url)
    eng = create_db_engine(url)
    yield eng
    eng.dispose()
