"""Registry, loading, and override helpers for domain profiles."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from synapse.domains.base import DomainProfile
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE

DEFAULT_DOMAIN_PROFILE = "biomedical"
_PROFILES: dict[str, DomainProfile] = {
    BIOMEDICAL_PROFILE.name: BIOMEDICAL_PROFILE,
    ENGINEERING_PROFILE.name: ENGINEERING_PROFILE,
}


def register_domain_profile(profile: DomainProfile, *, replace: bool = False) -> None:
    """Register a domain profile for lookup by name."""
    if profile.name in _PROFILES and not replace:
        raise ValueError(f"domain profile already registered: {profile.name}")
    _PROFILES[profile.name] = profile


def _deep_merge(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def apply_domain_profile_overrides(
    profile: DomainProfile,
    overrides: Mapping[str, Any] | None,
) -> DomainProfile:
    """Apply nested JSON-style overrides to a profile and re-validate it."""
    if not overrides:
        return profile
    merged = _deep_merge(profile.model_dump(mode="json"), overrides)
    try:
        return DomainProfile.model_validate(merged)
    except ValidationError as exc:
        raise ValueError(f"invalid domain profile overrides: {exc}") from exc


def load_domain_profile(
    path: str | Path,
    *,
    register: bool = False,
    replace: bool = False,
) -> DomainProfile:
    """Load a domain profile from a JSON or TOML file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"domain profile file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    try:
        if file_path.suffix.casefold() == ".toml":
            payload: Any = tomllib.loads(text)
        else:
            payload = json.loads(text)
        profile = DomainProfile.model_validate(payload)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid domain profile file {file_path}: {exc}") from exc
    if register:
        register_domain_profile(profile, replace=replace)
    return profile


def get_domain_profile(
    name: str = DEFAULT_DOMAIN_PROFILE,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> DomainProfile:
    """Return the domain profile registered under ``name`` with optional overrides."""
    try:
        profile = _PROFILES[name]
    except KeyError as exc:
        available = ", ".join(sorted(_PROFILES))
        raise LookupError(f"unknown domain profile {name!r}; available: {available}") from exc
    return apply_domain_profile_overrides(profile, overrides)


def resolve_domain_profile(
    name: str = DEFAULT_DOMAIN_PROFILE,
    *,
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> DomainProfile:
    """Resolve a profile from a file or registry and apply optional overrides."""
    profile = load_domain_profile(path) if path is not None else get_domain_profile(name)
    return apply_domain_profile_overrides(profile, overrides)


def available_domain_profiles() -> tuple[str, ...]:
    """Return registered domain profile names."""
    return tuple(sorted(_PROFILES))
