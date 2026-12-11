"""
Server-side controls for the public research demonstration.

Research mode preserves the unrestricted local development
environment. Public mode introduces conservative limits on
interactive conversational usage.
"""

import os
from time import monotonic
import logging
import sys
import traceback

# ============================================================
# PUBLIC DEPLOYMENT CONFIGURATION
# ============================================================

PUBLIC_MODE = (
    os.getenv("COMPANION_PUBLIC_MODE", "false")
    .strip()
    .lower()
    not in {"", "0", "false", "no", "off"}
)

MAX_PROMPT_CHARS = 4000
MAX_PROMPT_BYTES = 4000

MAX_CONVERSATION_TURNS = 30
MAX_ATTEMPTS_PER_HOUR = 40

MIN_ATTEMPT_INTERVAL = 3.0
WINDOW_SECONDS = 3600.0


# ============================================================
# SESSION-LEVEL REQUEST ADMISSION
# ============================================================

def reserve_prompt_attempt(
    attempts,
    prompt,
    conversation_turns,
    *,
    retry=False,
    now=None,
):
    """
    Return a rejection message or reserve one session attempt.

    The caller must retain attempts independently of
    conversation state.

    Rejected attempts do not consume allowance.
    Accepted retries consume allowance.

    The optional clock value supports deterministic testing.
    """

    now = monotonic() if now is None else now

    # Retain only attempts inside the rolling hourly window.
    attempts[:] = [
        t for t in attempts
        if now - t < WINDOW_SECONDS
    ]

    if not isinstance(prompt, str) or not prompt.strip():
        return "Enter a non-empty prompt."

    if (
        len(prompt) > MAX_PROMPT_CHARS
        or len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES
    ):
        return (
            "Please shorten your prompt to "
            "4,000 UTF-8 bytes or fewer."
        )

    # A retry does not create an additional conversation turn.
    if (
        not retry
        and conversation_turns >= MAX_CONVERSATION_TURNS
    ):
        return (
            "This conversation has reached 30 turns. "
            "Start a new conversation to continue."
        )

    if len(attempts) >= MAX_ATTEMPTS_PER_HOUR:
        return (
            "This session has reached its hourly allowance. "
            "Please try again later."
        )

    if (
        attempts
        and now - attempts[-1] < MIN_ATTEMPT_INTERVAL
    ):
        return (
            "Please allow at least three seconds "
            "between requests."
        )

    attempts.append(now)

    return None

def log_current_exception():
    """Preserve research diagnostics without exposing public request data."""
    if PUBLIC_MODE:
        error_type = sys.exc_info()[0]
        logging.getLogger("companion").warning(
            "Application operation failed (%s).",
            error_type.__name__ if error_type else "UnknownError",
        )
    else:
        traceback.print_exc()