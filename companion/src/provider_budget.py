"""Process-wide admission controls for hosted inference."""

import os
from collections import deque
from threading import Lock
from time import monotonic

from .public_access import PUBLIC_MODE

MAX_PROVIDER_CONTENT_BYTES = 10000

INFERENCE_ENABLED = os.getenv(
    "COMPANION_INFERENCE_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}


class PublicRequestBlocked(RuntimeError):
    """Safe, user-facing refusal to start a hosted request."""


class ProviderBudget:

    def __init__(self, per_minute=6, per_day=100, concurrent=2):

        self.per_minute = per_minute
        self.per_day = per_day
        self.concurrent = concurrent

        self._lock = Lock()

        self._attempts = {
            "chat": deque(),
            "contextual": deque(),
        }

        self._active = 0

    def acquire(self, kind, *, now=None):

        with self._lock:

            now = monotonic() if now is None else now
            attempts = self._attempts[kind]

            # Remove requests outside the rolling daily window.
            while attempts and now - attempts[0] >= 86400:
                attempts.popleft()

            if len(attempts) >= self.per_day:
                raise PublicRequestBlocked(
                    "The public demo has reached its daily "
                    "request allowance. Please return later."
                )

            recent = sum(now - t < 60 for t in attempts)

            if recent >= self.per_minute:
                raise PublicRequestBlocked(
                    "The public demo is receiving too many "
                    "requests. Please try again in a minute."
                )

            if self._active >= self.concurrent:
                raise PublicRequestBlocked(
                    "The public demo is busy. "
                    "Please try again shortly."
                )

            attempts.append(now)
            self._active += 1

    def release(self):

        with self._lock:

            if self._active <= 0:
                raise RuntimeError(
                    "No provider slot is active."
                )

            self._active -= 1


# Shared across sessions in the same application process.
_BUDGET = ProviderBudget()


def reserve_provider_request(kind, messages):

    # Emergency shutdown applies to both operating modes.
    if not INFERENCE_ENABLED:
        raise PublicRequestBlocked(
            "Hosted inference is temporarily unavailable."
        )

    # Preserve existing local research behavior.
    if not PUBLIC_MODE:
        return False

    content_bytes = sum(
        len(message["content"].encode("utf-8"))
        for message in messages
    )

    if content_bytes > MAX_PROVIDER_CONTENT_BYTES:
        raise PublicRequestBlocked(
            "The request is too large for the public demo. "
            "Try a shorter prompt or start a new conversation."
        )

    _BUDGET.acquire(kind)

    return True


def release_provider_request(acquired):

    if acquired:
        _BUDGET.release()