"""Tool specification model and catalog view helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from synapse.agent.schemas import (
    AgentToolCatalogV1,
    AgentToolDescriptorV1,
)
from synapse.config import AgentScope


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    scope: AgentScope
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[Any, Any], Any]
    read_only: bool = True
    destructive: bool = False


def build_catalog(specs: Sequence[ToolSpec]) -> AgentToolCatalogV1:
    descriptors = [
        AgentToolDescriptorV1(
            name=spec.name,
            description=spec.description,
            required_scope=spec.scope,
            read_only=spec.read_only,
            destructive=spec.destructive,
            input_schema=spec.input_model.model_json_schema(),
            output_schema=spec.output_model.model_json_schema(),
        )
        for spec in sorted(specs, key=lambda item: item.name)
    ]
    return AgentToolCatalogV1(tools=descriptors)
