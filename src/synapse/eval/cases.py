"""Golden Swanson benchmark cases."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GoldenConcept(_StrictModel):
    id: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    curies: list[str] = Field(default_factory=list)


class GoldenCase(_StrictModel):
    id: str = Field(min_length=1)
    entity_a_text: str = Field(min_length=1)
    entity_c_text: str = Field(min_length=1)
    a_synonyms: tuple[str, ...] = ()
    c_synonyms: tuple[str, ...] = ()
    before_year: int | None = None
    after_year: int | None = None
    positive: bool = True
    expected_novel: bool | None = None
    golden_concepts: list[GoldenConcept] = Field(default_factory=list)
    max_papers_per_side: int = Field(default=200, ge=1)
    max_search_ids: int = Field(default=2000, ge=1)
    max_direct_ids: int = Field(default=200, ge=0)
    citation_check_limit: int = Field(default=0, ge=0)
    bridge_top_k: int = Field(default=20, ge=1)
    llm_max_calls: int | None = Field(default=8, ge=1)
    llm_max_cost_usd: float | None = Field(default=1.0, ge=0)
    source_note: str = ""

    @model_validator(mode="after")
    def _validate_case(self) -> GoldenCase:
        if self.positive and not self.golden_concepts:
            raise ValueError("positive cases require at least one golden concept")
        if not self.positive and self.expected_novel is True:
            raise ValueError("negative controls cannot expect novelty")
        return self


_FISH_OIL_RAYNAUD = GoldenCase(
    id="fish_oil_raynaud_1986",
    entity_a_text="fish oil",
    entity_c_text="raynaud",
    a_synonyms=("fish oils",),
    c_synonyms=("raynaud's disease", "raynaud disease"),
    before_year=1986,
    positive=True,
    expected_novel=True,
    golden_concepts=[
        GoldenConcept(
            id="blood_viscosity",
            canonical_name="Blood Viscosity",
            aliases=[
                "blood viscosity",
                "plasma viscosity",
                "whole blood viscosity",
            ],
        ),
        GoldenConcept(
            id="platelet_aggregation",
            canonical_name="Platelet Aggregation",
            aliases=[
                "platelet aggregation",
                "platelet aggregability",
                "platelet aggregation response",
            ],
        ),
        GoldenConcept(
            id="thromboxane",
            canonical_name="Thromboxane",
            aliases=["thromboxane", "thromboxane a2", "thromboxane a₂"],
        ),
        GoldenConcept(
            id="vascular_reactivity",
            canonical_name="Vascular Reactivity",
            aliases=[
                "vascular reactivity",
                "vasoconstriction",
                "vascular responsiveness",
            ],
        ),
        GoldenConcept(
            id="erythrocyte_deformability",
            canonical_name="Erythrocyte Deformability",
            aliases=[
                "erythrocyte deformability",
                "red blood cell deformability",
                "red cell deformability",
            ],
        ),
    ],
    source_note=("Swanson (1986) fish oil -> Raynaud's syndrome, pre-1986 literature cutoff."),
)

_MAGNESIUM_MIGRAINE = GoldenCase(
    id="magnesium_migraine_1988",
    entity_a_text="magnesium",
    entity_c_text="migraine",
    c_synonyms=("migraine disorders", "migraine headache"),
    before_year=1988,
    positive=True,
    expected_novel=True,
    golden_concepts=[
        GoldenConcept(
            id="serotonin",
            canonical_name="Serotonin",
            aliases=["serotonin", "5-ht", "5-hydroxytryptamine"],
        ),
        GoldenConcept(
            id="platelet_aggregation",
            canonical_name="Platelet Aggregation",
            aliases=["platelet aggregation", "platelet aggregability"],
        ),
        GoldenConcept(
            id="cerebral_vasospasm",
            canonical_name="Cerebral Vasospasm",
            aliases=["cerebral vasospasm", "vasospasm", "cerebral vasoconstriction"],
        ),
        GoldenConcept(
            id="prostaglandins",
            canonical_name="Prostaglandins",
            aliases=["prostaglandins", "prostaglandin"],
        ),
        GoldenConcept(
            id="cortical_spreading_depression",
            canonical_name="Cortical Spreading Depression",
            aliases=["cortical spreading depression", "spreading depression"],
        ),
    ],
    source_note=(
        "Swanson (1988) magnesium -> migraine, pre-1988 literature cutoff; "
        "historical direct co-mentions exist and are reported as diagnostics."
    ),
)

_ASPIRIN_HEADACHE_CONTROL = GoldenCase(
    id="aspirin_headache_control",
    entity_a_text="aspirin",
    entity_c_text="headache",
    before_year=2020,
    positive=False,
    expected_novel=False,
    golden_concepts=[],
    max_papers_per_side=100,
    source_note=(
        "Negative control: aspirin and headache have abundant direct co-mention "
        "literature; the pipeline must not classify this pair as NOVEL."
    ),
)

CASES: dict[str, GoldenCase] = {
    case.id: case
    for case in (
        _FISH_OIL_RAYNAUD,
        _MAGNESIUM_MIGRAINE,
        _ASPIRIN_HEADACHE_CONTROL,
    )
}


def list_cases() -> list[GoldenCase]:
    return [CASES[case_id] for case_id in sorted(CASES)]


def get_case(case_id: str) -> GoldenCase:
    try:
        return CASES[case_id]
    except KeyError as exc:
        raise LookupError(f"unknown evaluation case: {case_id}") from exc


def select_cases(case_ids: list[str] | tuple[str, ...] | None = None) -> list[GoldenCase]:
    if case_ids is None:
        return list_cases()
    selected: list[GoldenCase] = []
    seen: set[str] = set()
    for case_id in case_ids:
        if case_id in seen:
            continue
        seen.add(case_id)
        selected.append(get_case(case_id))
    return sorted(selected, key=lambda case: case.id)
