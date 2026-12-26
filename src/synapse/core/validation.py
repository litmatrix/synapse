"""Generic structured validation plan models and verification."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.core.evidence import locate_evidence_span
from synapse.core.synthesis import VerificationError, VerificationReport
from synapse.domains.base import ValidationTemplate

VALIDATION_PLAN_VERSION = "validation-plan-v1"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationEvidenceReference(_StrictModel):
    """Grounded evidence reference for a structured validation plan item."""

    document_id: int | None = Field(default=None, ge=1)
    chunk_index: int | None = Field(default=None, ge=0)
    pmid: str | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _validate_reference(self) -> ValidationEvidenceReference:
        has_document_evidence = (
            self.document_id is not None
            and self.chunk_index is not None
            and bool(self.quote and self.quote.strip())
        )
        has_pmid = bool(self.pmid and self.pmid.strip())
        if not has_document_evidence and not has_pmid:
            raise ValueError("evidence reference requires pmid or document_id/chunk_index/quote")
        return self


class ValidationPlanItem(_StrictModel):
    """One concrete item inside a structured validation plan section."""

    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    linked_steps: list[int] = Field(default_factory=list)
    pmids: list[str] = Field(default_factory=list)
    evidence: list[ValidationEvidenceReference] = Field(default_factory=list)


class ValidationPlanSection(_StrictModel):
    """One named section of a structured validation plan."""

    name: str = Field(min_length=1)
    title: str = ""
    items: list[ValidationPlanItem] = Field(default_factory=list)


class StructuredValidationPlan(_StrictModel):
    """Domain-neutral structured validation plan aligned to a template."""

    objective: str = Field(min_length=1)
    sections: list[ValidationPlanSection] = Field(min_length=1)


def _normalize_section_name(name: str) -> str:
    return name.strip().casefold().replace(" ", "_")


def verify_validation_plan(
    plan: StructuredValidationPlan,
    *,
    template: ValidationTemplate,
    chain_length: int,
    allowed_pmids: Collection[str] | None = None,
    known_pmids: Collection[str] | None = None,
    chunk_texts: Mapping[tuple[int, int], str] | None = None,
) -> VerificationReport:
    """Verify a structured plan against a validation template and evidence context."""
    errors: list[VerificationError] = []
    checked: set[str] = set()
    allowed = set(allowed_pmids or ())
    known = set(known_pmids or ())
    section_specs = {_normalize_section_name(spec.name): spec for spec in template.sections}
    plan_sections: dict[str, ValidationPlanSection] = {}
    for plan_section in plan.sections:
        normalized = _normalize_section_name(plan_section.name)
        if normalized in plan_sections:
            errors.append(
                VerificationError(
                    code="duplicate_plan_section",
                    message=f"validation plan contains duplicate section {plan_section.name!r}",
                )
            )
            continue
        if normalized not in section_specs:
            errors.append(
                VerificationError(
                    code="unknown_plan_section",
                    message=(
                        f"validation plan section {plan_section.name!r} is not in the template"
                    ),
                )
            )
            continue
        plan_sections[normalized] = plan_section

    for normalized, spec in section_specs.items():
        section = plan_sections.get(normalized)
        if section is None:
            if spec.required:
                errors.append(
                    VerificationError(
                        code="missing_required_section",
                        message=f"required validation section {spec.name!r} is missing",
                    )
                )
            continue
        if len(section.items) < spec.min_items:
            errors.append(
                VerificationError(
                    code="section_too_few_items",
                    message=(
                        f"section {spec.name!r} has {len(section.items)} item(s); "
                        f"requires at least {spec.min_items}"
                    ),
                )
            )
        for index, item in enumerate(section.items):
            for step in item.linked_steps:
                if not 1 <= step <= chain_length:
                    errors.append(
                        VerificationError(
                            code="invalid_linked_step",
                            message=(
                                f"{spec.name}[{index}] references invalid chain step {step} "
                                f"(chain length {chain_length})"
                            ),
                            step=step,
                        )
                    )
            for pmid in item.pmids:
                checked.add(pmid)
                if pmid not in allowed:
                    code = "pmid_not_in_corpus" if pmid in known else "pmid_not_found"
                    errors.append(
                        VerificationError(
                            code=code,
                            message=(
                                f"{spec.name}[{index}] cites PMID {pmid} outside allowed corpus"
                            ),
                            pmid=pmid,
                        )
                    )
            for evidence in item.evidence:
                if evidence.pmid:
                    checked.add(evidence.pmid)
                    if evidence.pmid not in allowed:
                        code = "pmid_not_in_corpus" if evidence.pmid in known else "pmid_not_found"
                        errors.append(
                            VerificationError(
                                code=code,
                                message=(
                                    f"{spec.name}[{index}] evidence cites PMID "
                                    f"{evidence.pmid} outside allowed corpus"
                                ),
                                pmid=evidence.pmid,
                            )
                        )
                if (
                    evidence.document_id is not None
                    and evidence.chunk_index is not None
                    and evidence.quote
                    and chunk_texts is not None
                ):
                    chunk_text = chunk_texts.get((evidence.document_id, evidence.chunk_index))
                    if (
                        chunk_text is None
                        or locate_evidence_span(
                            evidence.quote,
                            chunk_text,
                            allow_normalized=True,
                        )
                        is None
                    ):
                        errors.append(
                            VerificationError(
                                code="ungrounded_plan_evidence",
                                message=(
                                    f"{spec.name}[{index}] evidence quote is not grounded in "
                                    f"document {evidence.document_id} chunk "
                                    f"{evidence.chunk_index}"
                                ),
                            )
                        )
            if spec.requires_evidence and not item.evidence and not item.pmids:
                errors.append(
                    VerificationError(
                        code="missing_plan_evidence",
                        message=(
                            f"{spec.name}[{index}] requires at least one grounded "
                            "evidence reference"
                        ),
                    )
                )
    return VerificationReport(
        passed=not errors,
        checked_pmids=sorted(checked),
        errors=errors,
    )


def flatten_validation_plan(plan: StructuredValidationPlan) -> list[str]:
    """Render a structured plan into deterministic legacy summary strings."""
    lines: list[str] = [f"Objective: {plan.objective}"]
    for section in plan.sections:
        title = section.title or section.name
        for item in section.items:
            lines.append(f"{title}: {item.title} — {item.description}")
    return lines


def plan_section_names(template: ValidationTemplate) -> tuple[str, ...]:
    """Return normalized section names declared by a validation template."""
    return tuple(spec.name for spec in template.sections)


PlanKind = Literal["structured_plan", "biomedical_protocol"]
