# Synapse

Autonomous literature-based discovery (LBD) agent for finding testable
hypotheses across disjoint biomedical literatures (Swanson's ABC model:
`A → B → C`).

Given an intervention `A` (e.g. a drug) and an endpoint `C` (e.g. a disease),
Synapse retrieves the two literatures separately, extracts normalized
biomedical entities, ranks bridging mediators `B`, and synthesizes a
cited, testable mechanistic hypothesis.

> Status: early development. Configuration and the persistence layer are
> implemented; the retrieval, reasoning, and reporting pipeline stages are not
> yet available.

## Requirements

- Python 3.11 (managed by [`uv`](https://docs.astral.sh/uv/))
- An LLM provider API key (for later stages; see `.env.example`)

## Setup

```bash
uv sync
cp .env.example .env   # then fill in API keys as needed
```

Optional extras:

```bash
uv sync --extra ui        # Streamlit dashboard
uv sync --extra postgres  # PostgreSQL driver
uv sync --extra ner       # local biomedical NER (scispacy/spacy)
uv sync --extra analysis  # pandas/numpy/scipy
```

## CLI

```bash
uv run synapse --help
uv run synapse --version
uv run synapse config      # show resolved settings with secrets redacted
```

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

Tests run offline by default. Tests marked `live` hit external APIs and are
opt-in (`uv run pytest -m live`).

## Database

Synapse uses SQLAlchemy with SQLite for local runs (the same models can be
pointed at PostgreSQL via `SYNAPSE_DB__URL`). Initialize or upgrade the
database with Alembic:

```bash
uv run alembic upgrade head
```

Key tables:

- `papers` + `papers_fts` (FTS5 full-text search over title and abstract)
- `entities`, `entity_aliases`, and `mentions` (normalized Paper-to-entity links)
- `entity_cooccurrence` (materialized, scope-keyed bridge pair counts)
- `runs`, `run_papers`, `run_bridges`, and `hypotheses` (pipeline outputs)
- `http_cache` and `llm_calls` (raw API responses and prompt/model provenance)

SQLite connections enable foreign keys, a busy timeout, and WAL journaling.
Schema changes are made by editing `src/synapse/db/models.py` and generating a
migration:

```bash
uv run alembic revision --autogenerate -m "describe change"
# review the generated file under migrations/versions/ before applying
uv run alembic upgrade head
```

FTS5 tables and their triggers are managed manually in migrations and excluded
from autogenerate. Tests apply migrations to temporary SQLite files.

## Configuration

Settings are loaded from environment variables and `.env` using the
`SYNAPSE_` prefix. Nested settings use `__`, for example:

```bash
SYNAPSE_DB__URL=sqlite:///./data/synapse.db
SYNAPSE_PUBMED__API_KEY=...
SYNAPSE_LLM__MODEL=gpt-4o-mini
```

See `.env.example` for the full list.

## Project Layout

```text
migrations/            # Alembic migration environment and revisions
src/synapse/
├── __init__.py
├── config.py          # pydantic-settings configuration
├── cli.py             # Typer CLI entry point
└── db/
    ├── base.py        # declarative base, enums, UTC datetime type
    ├── engine.py      # engine factory, SQLite pragmas, session scope
    ├── models.py      # SQLAlchemy ORM models
    ├── migrations.py  # programmatic Alembic helpers
    └── repositories/  # paper, entity, mention, co-occurrence, run, cache repos
tests/                 # offline unit and integration tests
app/                   # Streamlit dashboard (later)
```
