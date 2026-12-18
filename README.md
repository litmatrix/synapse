# Synapse

Autonomous literature-based discovery (LBD) agent for finding testable
hypotheses across disjoint biomedical literatures (Swanson's ABC model:
`A → B → C`).

Given an intervention `A` (e.g. a drug) and an endpoint `C` (e.g. a disease),
Synapse retrieves the two literatures separately, extracts normalized
biomedical entities, ranks bridging mediators `B`, and synthesizes a
cited, testable mechanistic hypothesis.

> Status: early project scaffold. The pipeline stages are not implemented yet.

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
src/synapse/
├── __init__.py
├── config.py   # pydantic-settings configuration
└── cli.py      # Typer CLI entry point
tests/          # offline unit tests
app/            # Streamlit dashboard (later)
```
