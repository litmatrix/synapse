"""CLI tests for MCP/API schema/catalog commands and agent config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings

runner = CliRunner()


def _env(tmp_path: Path, monkeypatch: Any, *, token: str | None = "cli-agent-token") -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'cli-agent.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    if token is not None:
        monkeypatch.setenv("SYNAPSE_AGENT_API__AUTH_TOKEN", token)
    get_settings.cache_clear()


def test_agent_help_config_and_tool_catalog_cli(tmp_path: Path, monkeypatch: Any) -> None:
    _env(tmp_path, monkeypatch)
    settings = get_settings()
    assert settings.agent_api.scopes == ["read"]
    assert settings.agent_api.http_host == "127.0.0.1"
    dumped = settings.model_dump(mode="json")
    assert "cli-agent-token" not in json.dumps(dumped)
    assert "**********" in json.dumps(dumped)

    for args in (["mcp", "--help"], ["api", "--help"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.stdout
        assert "serve" in result.stdout

    listed = runner.invoke(app, ["mcp", "tools", "--json"])
    assert listed.exit_code == 0, listed.stdout
    payload = json.loads(listed.stdout)
    assert payload["schema_version"] == "cli-json-v1"
    assert payload["ok"] is True
    assert payload["data"]["schema_version"] == "agent-tool-catalog-v1"
    assert {tool["name"] for tool in payload["data"]["tools"]} >= {
        "search_papers",
        "get_evidence_trail",
        "run_pipeline",
    }
    assert "cli-agent-token" not in listed.stdout

    human = runner.invoke(app, ["mcp", "tools"])
    assert human.exit_code == 0, human.stdout
    assert "search_papers" in human.stdout
    assert "scope=read" in human.stdout

    schema_path = tmp_path / "openapi.json"
    schema = runner.invoke(app, ["api", "schema", "--output", str(schema_path)])
    assert schema.exit_code == 0, schema.stdout
    document = json.loads(schema_path.read_text(encoding="utf-8"))
    assert document["openapi"] == "3.1.0"
    assert "/v1/tools/search_papers" in document["paths"]
    assert "bearerAuth" in document["components"]["securitySchemes"]


def test_agent_serve_requires_token_and_loopback(tmp_path: Path, monkeypatch: Any) -> None:
    _env(tmp_path, monkeypatch, token=None)
    missing = runner.invoke(app, ["mcp", "serve"])
    assert missing.exit_code == 1
    assert "auth_required" in missing.stderr or "auth_required" in missing.stdout

    _env(tmp_path, monkeypatch, token="serve-token")
    remote = runner.invoke(app, ["api", "serve", "--host", "0.0.0.0"])
    assert remote.exit_code == 1
    assert "allow_remote" in remote.stderr or "allow_remote" in remote.stdout
