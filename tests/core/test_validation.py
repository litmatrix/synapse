"""Tests for generic structured validation plan models and verification."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.core.validation import (
    VALIDATION_PLAN_VERSION,
    StructuredValidationPlan,
    ValidationEvidenceReference,
    ValidationPlanItem,
    ValidationPlanSection,
    flatten_validation_plan,
    verify_validation_plan,
)
from synapse.domains.base import ValidationSectionSpec, ValidationTemplate
from synapse.domains.registry import get_domain_profile


def _template() -> ValidationTemplate:
    return get_domain_profile("engineering").validation


def _item(
    title: str = "Run thermal test",
    *,
    linked_steps: list[int] | None = None,
    pmids: list[str] | None = None,
    evidence: list[ValidationEvidenceReference] | None = None,
) -> ValidationPlanItem:
    return ValidationPlanItem(
        title=title,
        description="Measure the predicted effect with controlled inputs.",
        linked_steps=linked_steps if linked_steps is not None else [1, 2],
        pmids=pmids if pmids is not None else ["101"],
        evidence=evidence
        if evidence is not None
        else [
            ValidationEvidenceReference(
                document_id=1,
                chunk_index=0,
                quote="Coolant flow lowers peak cell temperature.",
            )
        ],
    )


def _valid_plan() -> StructuredValidationPlan:
    template = _template()
    sections = [
        ValidationPlanSection(
            name=spec.name,
            title=spec.title,
            items=[_item(f"{spec.title} item")],
        )
        for spec in template.sections
        if spec.required
    ]
    return StructuredValidationPlan(
        objective="Validate the proposed coolant mechanism.",
        sections=sections,
    )


def _context() -> dict[str, object]:
    return {
        "template": _template(),
        "chain_length": 2,
        "allowed_pmids": {"101"},
        "known_pmids": {"101", "999"},
        "chunk_texts": {
            (1, 0): "Coolant flow lowers peak cell temperature.",
        },
    }


def test_validation_plan_models_validate_evidence_references() -> None:
    assert VALIDATION_PLAN_VERSION == "validation-plan-v1"
    with pytest.raises(ValidationError):
        ValidationEvidenceReference()
    with pytest.raises(ValidationError):
        ValidationEvidenceReference(document_id=1, chunk_index=0)
    with pytest.raises(ValidationError):
        ValidationEvidenceReference(quote="quote only")
    assert ValidationEvidenceReference(pmid="101").pmid == "101"
    assert (
        ValidationEvidenceReference(
            document_id=1,
            chunk_index=0,
            quote="Coolant flow lowers peak cell temperature.",
        ).document_id
        == 1
    )


def test_verify_validation_plan_accepts_valid_plan() -> None:
    plan = _valid_plan()

    report = verify_validation_plan(plan, **_context())  # type: ignore[arg-type]

    assert report.passed is True
    assert report.checked_pmids == ["101"]
    assert report.errors == []
    lines = flatten_validation_plan(plan)
    assert lines[0] == "Objective: Validate the proposed coolant mechanism."
    assert any("Experimental Design: Experimental Design item" in line for line in lines)


def test_verify_validation_plan_reports_structure_and_reference_errors() -> None:
    context = _context()
    plan = _valid_plan()

    missing = plan.model_copy(
        update={"sections": [section for section in plan.sections if section.name != "objective"]}
    )
    report = verify_validation_plan(missing, **context)  # type: ignore[arg-type]
    assert "missing_required_section" in [error.code for error in report.errors]

    empty_section = plan.sections[0].model_copy(update={"items": []})
    too_few = plan.model_copy(update={"sections": [empty_section, *plan.sections[1:]]})
    report = verify_validation_plan(too_few, **context)  # type: ignore[arg-type]
    assert "section_too_few_items" in [error.code for error in report.errors]

    bad_step = plan.model_copy(
        update={
            "sections": [
                plan.sections[0].model_copy(update={"items": [_item(linked_steps=[5])]}),
                *plan.sections[1:],
            ]
        }
    )
    report = verify_validation_plan(bad_step, **context)  # type: ignore[arg-type]
    assert "invalid_linked_step" in [error.code for error in report.errors]

    outside = plan.model_copy(
        update={
            "sections": [
                plan.sections[0].model_copy(update={"items": [_item(pmids=["999"])]}),
                *plan.sections[1:],
            ]
        }
    )
    report = verify_validation_plan(outside, **context)  # type: ignore[arg-type]
    assert "pmid_not_in_corpus" in [error.code for error in report.errors]

    unknown_pmid = plan.model_copy(
        update={
            "sections": [
                plan.sections[0].model_copy(update={"items": [_item(pmids=["888"])]}),
                *plan.sections[1:],
            ]
        }
    )
    report = verify_validation_plan(unknown_pmid, **context)  # type: ignore[arg-type]
    assert "pmid_not_found" in [error.code for error in report.errors]

    ungrounded = plan.model_copy(
        update={
            "sections": [
                plan.sections[0].model_copy(
                    update={
                        "items": [
                            _item(
                                evidence=[
                                    ValidationEvidenceReference(
                                        document_id=1,
                                        chunk_index=0,
                                        quote="fabricated quote",
                                    )
                                ]
                            )
                        ]
                    }
                ),
                *plan.sections[1:],
            ]
        }
    )
    report = verify_validation_plan(ungrounded, **context)  # type: ignore[arg-type]
    assert "ungrounded_plan_evidence" in [error.code for error in report.errors]

    unknown_section = plan.model_copy(
        update={
            "sections": [
                *plan.sections,
                ValidationPlanSection(
                    name="not_in_template",
                    title="Unknown",
                    items=[_item()],
                ),
            ]
        }
    )
    report = verify_validation_plan(unknown_section, **context)  # type: ignore[arg-type]
    assert "unknown_plan_section" in [error.code for error in report.errors]

    duplicate = plan.model_copy(update={"sections": [*plan.sections, plan.sections[0]]})
    report = verify_validation_plan(duplicate, **context)  # type: ignore[arg-type]
    assert "duplicate_plan_section" in [error.code for error in report.errors]


def test_verify_validation_plan_enforces_declarative_section_rules() -> None:
    template = ValidationTemplate(
        id="custom-template",
        version="v1",
        title="Custom Plan",
        schema_name="CustomPlan",
        system_prompt="system",
        task_instructions="task",
        repair_instructions="repair",
        sections=(
            ValidationSectionSpec(
                name="design",
                title="Design",
                min_items=2,
                requires_evidence=True,
            ),
            ValidationSectionSpec(
                name="notes",
                title="Notes",
                required=False,
                min_items=0,
            ),
        ),
    )
    plan = StructuredValidationPlan(
        objective="Custom objective.",
        sections=[
            ValidationPlanSection(
                name="design",
                title="Design",
                items=[
                    ValidationPlanItem(title="One", description="First item."),
                    ValidationPlanItem(title="Two", description="Second item."),
                ],
            )
        ],
    )

    report = verify_validation_plan(
        plan,
        template=template,
        chain_length=2,
        allowed_pmids=set(),
        known_pmids=set(),
        chunk_texts={},
    )

    codes = [error.code for error in report.errors]
    assert codes.count("missing_plan_evidence") == 2
    assert "missing_required_section" not in codes
