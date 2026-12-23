"""Registry of available domain profiles."""

from __future__ import annotations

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


def get_domain_profile(name: str = DEFAULT_DOMAIN_PROFILE) -> DomainProfile:
    """Return the domain profile registered under ``name``."""
    try:
        return _PROFILES[name]
    except KeyError as exc:
        available = ", ".join(sorted(_PROFILES))
        raise LookupError(f"unknown domain profile {name!r}; available: {available}") from exc


def available_domain_profiles() -> tuple[str, ...]:
    """Return registered domain profile names."""
    return tuple(sorted(_PROFILES))
