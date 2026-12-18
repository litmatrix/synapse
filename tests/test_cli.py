"""Tests for the Synapse command-line interface."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from synapse import __version__
from synapse.cli import app

runner = CliRunner()


def test_help() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "synapse" in result.stdout.lower()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"synapse {__version__}"


def test_config_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_PUBMED__API_KEY", "super-secret")

    result = runner.invoke(app, ["config"])

    assert result.exit_code == 0
    assert "super-secret" not in result.stdout
    payload = json.loads(result.stdout)
    assert payload["pubmed"]["api_key"] == "**********"
