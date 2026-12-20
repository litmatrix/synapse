"""Cooperative cancellation primitives shared by pipeline components."""

from __future__ import annotations

import threading


class PipelineCancelledError(Exception):
    """Raised when an in-progress pipeline run is cooperatively cancelled."""

    def __init__(
        self,
        message: str = "cancelled by user",
        *,
        run_id: str | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.stage = stage


class CancellationToken:
    """Thread-safe cancellation flag checked cooperatively by pipeline code."""

    def __init__(self, *, event: threading.Event | None = None) -> None:
        self._event = event or threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait up to ``timeout`` seconds; return whether cancellation was requested."""
        return self._event.wait(timeout)

    def raise_if_cancelled(
        self,
        *,
        run_id: str | None = None,
        stage: str | None = None,
    ) -> None:
        if self._event.is_set():
            raise PipelineCancelledError(run_id=run_id, stage=stage)
