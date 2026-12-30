"""Small thread-safe token-bucket rate limiter with injectable clock."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after_seconds: float = 0.0
    remaining: float = 0.0


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketRateLimiter:
    """Per-principal bounded token bucket."""

    def __init__(
        self,
        *,
        per_minute: int,
        burst: int,
        clock: Callable[[], float] | None = None,
        max_keys: int = 256,
    ) -> None:
        self._rate_per_second = max(per_minute, 1) / 60.0
        self._capacity = max(float(burst), 1.0)
        self._clock = clock or time.monotonic
        self._max_keys = max_keys
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> RateLimitDecision:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_keys:
                    oldest = min(self._buckets, key=lambda item: self._buckets[item].updated_at)
                    self._buckets.pop(oldest, None)
                bucket = _Bucket(tokens=self._capacity, updated_at=now)
                self._buckets[key] = bucket
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._rate_per_second)
            bucket.updated_at = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return RateLimitDecision(allowed=True, remaining=bucket.tokens)
            deficit = 1.0 - bucket.tokens
            retry = deficit / self._rate_per_second if self._rate_per_second > 0 else 60.0
            return RateLimitDecision(
                allowed=False,
                retry_after_seconds=retry,
                remaining=bucket.tokens,
            )
