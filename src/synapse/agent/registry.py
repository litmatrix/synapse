"""Authenticated, bounded, audited tool registry."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from synapse.agent.catalog import ToolSpec, build_catalog
from synapse.agent.errors import AgentError, sanitize_details
from synapse.agent.schemas import (
    AgentErrorEnvelopeV1,
    AgentErrorViewV1,
    AgentResultEnvelopeV1,
    AgentToolCatalogV1,
)
from synapse.core.audit import canonical_json


class ToolRegistry:
    def __init__(self, runtime: Any, specs: list[ToolSpec]) -> None:
        self._runtime = runtime
        self._specs = {spec.name: spec for spec in specs}
        self._ordered = sorted(specs, key=lambda item: item.name)

    def specs(self) -> list[ToolSpec]:
        return list(self._ordered)

    def catalog(self) -> AgentToolCatalogV1:
        return build_catalog(self._ordered)

    def spec(self, name: str) -> ToolSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise AgentError("tool_not_found", f"tool not found: {name}")
        return spec

    def describe_mcp_tools(self) -> list[dict[str, Any]]:
        catalog = self.catalog()
        return [
            {
                "name": descriptor.name,
                "description": descriptor.description,
                "inputSchema": descriptor.input_schema,
                "outputSchema": descriptor.output_schema,
                "annotations": {
                    "readOnlyHint": descriptor.read_only,
                    "destructiveHint": descriptor.destructive,
                    "idempotentHint": descriptor.read_only,
                    "openWorldHint": descriptor.required_scope == "run",
                },
            }
            for descriptor in catalog.tools
        ]

    def _error_model(self, exc: AgentError) -> AgentErrorViewV1:
        return AgentErrorViewV1(
            code=exc.code,
            message=exc.message,
            details=sanitize_details(exc.details),
        )

    def _safe_args_hash(self, payload: Any) -> str | None:
        try:
            if isinstance(payload, BaseModel):
                value: Any = payload.model_dump(mode="json")
            elif isinstance(payload, Mapping):
                value = dict(payload)
            else:
                return None
            text = canonical_json(value)
            return hashlib.sha256(text.encode("utf-8")).hexdigest()
        except Exception:
            return None

    def _validate_input(self, spec: ToolSpec, raw: Any) -> BaseModel:
        if isinstance(raw, spec.input_model):
            return raw
        if isinstance(raw, BaseModel):
            raw = raw.model_dump(mode="json")
        try:
            return spec.input_model.model_validate(raw)
        except ValidationError as exc:
            errors = [
                {
                    "type": str(error.get("type", "")),
                    "loc": [str(part) for part in error.get("loc", ())],
                    "msg": str(error.get("msg", "")),
                }
                for error in exc.errors(include_url=False, include_input=False)
            ]
            raise AgentError(
                "invalid_tool_input",
                f"input for tool {spec.name} failed validation",
                details={"errors": errors[:20]},
            ) from exc

    def _serialize_output(
        self,
        spec: ToolSpec,
        raw: Any,
    ) -> tuple[dict[str, Any], bool, list[str]]:
        if isinstance(raw, spec.output_model):
            validated: BaseModel = raw
        elif isinstance(raw, BaseModel):
            validated = spec.output_model.model_validate(raw.model_dump(mode="json"))
        else:
            validated = spec.output_model.model_validate(raw)
        data = validated.model_dump(mode="json")
        truncated = bool(data.get("truncated")) if isinstance(data, dict) else False
        warnings_raw = data.get("warnings") if isinstance(data, dict) else None
        warnings = (
            [str(item) for item in warnings_raw if isinstance(item, str)]
            if isinstance(warnings_raw, list)
            else []
        )
        max_bytes = self._runtime.settings.agent_api.max_response_bytes
        encoded = json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if len(encoded) > max_bytes:
            truncated = True
            if "response_truncated" not in warnings:
                warnings.append("response_truncated")
            fallback = {
                "truncated": True,
                "original_bytes": len(encoded),
                "message": "response exceeded max_response_bytes",
            }
            return fallback, True, warnings
        return data, truncated, warnings

    def invoke(
        self,
        tool_name: str,
        arguments: Any,
        *,
        token: str | None,
        transport: str = "internal",
        request_id: str | None = None,
    ) -> AgentResultEnvelopeV1:
        request_id = request_id or str(uuid4())
        started = time.monotonic()
        principal = None
        spec: ToolSpec | None = None
        args_hash = self._safe_args_hash(arguments)
        status = "error"
        error_code: str | None = None
        result_bytes: int | None = None
        result_truncated = False

        try:
            principal = self._runtime.authorizer.authenticate(token)
            spec = self.spec(tool_name)
            decision = self._runtime.rate_limiter.check(principal.fingerprint)
            if not decision.allowed:
                status = "rate_limited"
                retry_after = max(1, math.ceil(decision.retry_after_seconds))
                raise AgentError(
                    "rate_limit_exceeded",
                    "agent API rate limit exceeded",
                    details={"retry_after_seconds": retry_after},
                )
            payload = self._validate_input(spec, arguments)
            args_hash = self._safe_args_hash(payload)
            self._runtime.authorizer.authorize(principal, spec.scope)
            raw = spec.handler(self._runtime, payload)
            data, result_truncated, warnings = self._serialize_output(spec, raw)
            result_bytes = len(
                json.dumps(
                    data,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=spec.name,
                ok=True,
                data=data,
                error=None,
                truncated=result_truncated,
                warnings=warnings,
            )
            status = "ok"
            self._record_audit(
                spec=spec,
                principal_fingerprint=principal.fingerprint,
                request_id=request_id,
                transport=transport,
                status=status,
                error_code=None,
                duration_ms=(time.monotonic() - started) * 1000,
                args_sha256=args_hash,
                result_bytes=result_bytes,
                truncated=result_truncated,
                fail_closed=not spec.read_only or spec.scope == "run",
            )
            return result
        except AgentError as exc:
            error_code = exc.code
            if status != "rate_limited":
                status = (
                    "denied"
                    if exc.code
                    in {
                        "auth_required",
                        "invalid_token",
                        "insufficient_scope",
                    }
                    else "error"
                )
            error = self._error_model(exc)
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=tool_name if spec is not None else "unknown",
                ok=False,
                data=None,
                error=error,
                truncated=False,
                warnings=[],
            )
        except ValidationError:
            error_code = "invalid_tool_input"
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=spec.name if spec else tool_name,
                ok=False,
                error=AgentErrorViewV1(
                    code=error_code,
                    message="tool input failed validation",
                ),
            )
        except LookupError as exc:
            message = str(exc)
            lowered = message.casefold()
            if "collection" in lowered:
                error_code = "collection_not_found"
            elif "run" in lowered:
                error_code = "run_not_found"
            elif "paper" in lowered:
                error_code = "paper_not_found"
            elif "tag" in lowered:
                error_code = "tag_not_found"
            elif "note" in lowered:
                error_code = "note_not_found"
            elif "document" in lowered:
                error_code = "document_not_found"
            else:
                error_code = "not_found"
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=spec.name if spec else tool_name,
                ok=False,
                error=AgentErrorViewV1(code=error_code, message=message[:500]),
            )
        except ValueError as exc:
            error_code = "validation_error"
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=spec.name if spec else tool_name,
                ok=False,
                error=AgentErrorViewV1(code=error_code, message=str(exc)[:500]),
            )
        except Exception as exc:
            error_code = "tool_execution_failed"
            result = AgentResultEnvelopeV1(
                request_id=request_id,
                tool=spec.name if spec else tool_name,
                ok=False,
                error=AgentErrorViewV1(
                    code=error_code,
                    message="tool execution failed",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        self._record_audit(
            spec=spec,
            principal_fingerprint=principal.fingerprint if principal else None,
            request_id=request_id,
            transport=transport,
            status=status,
            error_code=error_code,
            duration_ms=(time.monotonic() - started) * 1000,
            args_sha256=args_hash,
            result_bytes=result_bytes,
            truncated=result_truncated,
            fail_closed=False,
        )
        return result

    def _record_audit(
        self,
        *,
        spec: ToolSpec | None,
        principal_fingerprint: str | None,
        request_id: str,
        transport: str,
        status: str,
        error_code: str | None,
        duration_ms: float,
        args_sha256: str | None,
        result_bytes: int | None,
        truncated: bool,
        fail_closed: bool,
    ) -> None:
        self._runtime.audit_logger.record(
            request_id=request_id,
            transport=transport,
            tool_name=spec.name if spec else "unknown",
            required_scope=spec.scope if spec else "read",
            status=status,
            error_code=error_code,
            duration_ms=int(duration_ms),
            token_fingerprint=principal_fingerprint,
            args_sha256=args_sha256,
            result_bytes=result_bytes,
            truncated=truncated,
            fail_closed=fail_closed,
        )


def error_envelope(result: AgentResultEnvelopeV1) -> AgentErrorEnvelopeV1:
    if result.error is None:
        raise ValueError("result does not contain an error")
    return AgentErrorEnvelopeV1(request_id=result.request_id, error=result.error)
