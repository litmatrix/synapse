"""Tests for the HTTP rate limiter."""

from __future__ import annotations

from typing import Any

import pytest

from synapse.clients.base import RateLimiter


def test_rate_limiter_spaces_requests(fake_clock: Any) -> None:
    limiter = RateLimiter(2.0, clock=fake_clock.clock, sleep=fake_clock.sleep)

    limiter.acquire()
    limiter.acquire()
    limiter.acquire()

    assert fake_clock.sleeps == [0.5, 0.5]
    assert fake_clock.now == 1.0


def test_rate_limiter_first_call_is_immediate(fake_clock: Any) -> None:
    limiter = RateLimiter(10.0, clock=fake_clock.clock, sleep=fake_clock.sleep)

    limiter.acquire()

    assert fake_clock.sleeps == []
    assert fake_clock.now == 0.0


def test_rate_limiter_waits_when_clock_advances_past_interval(fake_clock: Any) -> None:
    limiter = RateLimiter(1.0, clock=fake_clock.clock, sleep=fake_clock.sleep)

    limiter.acquire()
    fake_clock.now = 5.0
    limiter.acquire()

    assert fake_clock.sleeps == []


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_rate_limiter_rejects_non_positive_rate(rate: float) -> None:
    with pytest.raises(ValueError):
        RateLimiter(rate)
