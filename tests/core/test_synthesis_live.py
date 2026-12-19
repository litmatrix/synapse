"""Opt-in live LLM structured-output smoke test.

Run with ``uv run pytest -m live``. Skips when no provider API key is present.
"""

from __future__ import annotations

import os

import pytest
from pydantic import BaseModel
from sqlalchemy.engine import Engine

from synapse.clients.llm import LLMClient
from synapse.config import Settings

pytestmark = pytest.mark.live


class _LiveSmoke(BaseModel):
    ok: bool
    note: str


def test_structured_output_live_smoke(engine: Engine) -> None:
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")

    settings = Settings(_env_file=None)
    client = LLMClient(settings=settings.llm, engine=engine)
    result = client.complete_structured(
        response_model=_LiveSmoke,
        messages=[
            {
                "role": "user",
                "content": 'Return JSON matching the schema with ok=true and note="live".',
            }
        ],
        run_id=None,
        stage="live_llm_smoke",
        prompt_template_version="live-llm-smoke-v1",
        max_output_tokens=100,
    )

    assert result.output.ok is True
    assert result.output.note
    assert result.model
