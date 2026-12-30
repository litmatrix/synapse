"""SQLAlchemy base, custom column types, and domain enums."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import DateTime, MetaData
from sqlalchemy import Enum as SAEnum
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for all Synapse ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Persist timezone-aware datetimes as UTC on SQLite and PostgreSQL."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("UTCDateTime requires a timezone-aware datetime")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class PaperSource(StrEnum):
    PUBMED = "pubmed"
    EUROPEPMC = "europepmc"
    SEMANTICSCHOLAR = "semanticscholar"
    OPENALEX = "openalex"
    MANUAL = "manual"


class EntityType(StrEnum):
    GENE = "GENE"
    PROTEIN = "PROTEIN"
    CHEMICAL = "CHEMICAL"
    DISEASE = "DISEASE"
    PATHWAY = "PATHWAY"
    PHENOTYPE = "PHENOTYPE"
    OTHER = "OTHER"


class MentionSource(StrEnum):
    PUBTATOR3 = "pubtator3"
    NER = "ner"
    MANUAL = "manual"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunPaperSide(StrEnum):
    A = "A"
    C = "C"
    EXCLUDED = "EXCLUDED"


class NoveltyStatus(StrEnum):
    NOVEL = "novel"
    SEMI_NOVEL = "semi_novel"
    KNOWN = "known"


class CollectionKind(StrEnum):
    PROJECT = "project"
    COLLECTION = "collection"
    READING_LIST = "reading_list"


class ClaimStatus(StrEnum):
    PROPOSED = "proposed"
    SUPPORTED = "supported"
    CONTESTED = "contested"
    VALIDATED = "validated"
    REJECTED = "rejected"
    STALE = "stale"


class ClaimStance(StrEnum):
    SUPPORTING = "supporting"
    OPPOSING = "opposing"
    CONTEXT = "context"


class ClaimLinkRole(StrEnum):
    SUPPORTING = "supporting"
    OPPOSING = "opposing"
    CONTEXT = "context"
    REFERENCE = "reference"


class ClaimTargetKind(StrEnum):
    SAVED_PAPER = "saved_paper"
    PAPER = "paper"
    RUN = "run"
    LOCAL_RUN = "local_run"
    HYPOTHESIS = "hypothesis"
    PATTERN = "pattern"


class AlertScopeKind(StrEnum):
    COLLECTION = "collection"
    QUERY = "query"


class AlertSourceKind(StrEnum):
    COLLECTION = "collection"
    LOCAL_RUN = "local_run"
    PIPELINE_RUN = "pipeline_run"


class AlertKind(StrEnum):
    NEW_SUPPORTING_EVIDENCE = "new_supporting_evidence"
    NEW_OPPOSING_EVIDENCE = "new_opposing_evidence"
    NEW_CONTRADICTION = "new_contradiction"
    GAP_FILLED = "gap_filled"
    NEW_TRANSFER_CANDIDATE = "new_transfer_candidate"
    SOURCE_DOCUMENT_CHANGED = "source_document_changed"
    SOURCE_DOCUMENT_RETRACTED = "source_document_retracted"


class AlertStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    DISMISSED = "dismissed"


def enum_type(enum_cls: type[StrEnum], name: str) -> SAEnum:
    """Build a portable VARCHAR-backed enum column type using member values."""
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        validate_strings=True,
        values_callable=lambda cls: [member.value for member in cls],
    )
