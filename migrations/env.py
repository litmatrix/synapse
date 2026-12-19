"""Alembic environment for Synapse."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import Connection
from sqlalchemy.sql.schema import SchemaItem

from synapse.config import ensure_runtime_dirs, get_settings
from synapse.db import models  # noqa: F401 - populate Base.metadata
from synapse.db.base import Base

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    override = config.attributes.get("db_url")
    if override:
        return str(override)
    settings = get_settings()
    ensure_runtime_dirs(settings)
    return settings.db.url


def _include_object(
    obj: SchemaItem | None,
    name: str | None,
    type_: str,
    reflected: bool,
    compare_to: SchemaItem | None,
) -> bool:
    # FTS5 virtual tables and their shadow tables are managed manually.
    if type_ == "table" and name is not None:
        return not (name == "papers_fts" or name.startswith("papers_fts_"))
    return True


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        compare_type=True,
        include_object=_include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_with_connection(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
        compare_type=True,
        include_object=_include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            _run_with_connection(connection)
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
