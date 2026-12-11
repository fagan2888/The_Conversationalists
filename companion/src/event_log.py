"""
Lightweight session-level event logging.

HIGH-LEVEL OVERVIEW
-------------------
Complement existing conversation and analytical records with
a chronological history of application lifecycle events.

DATA FLOW
---------
Application lifecycle action
    -> structured event
    -> session-level event history
    -> aggregate diagnostics and JSON export.

RESPONSIBILITIES
----------------
- Preserve failed and successful response attempts.
- Track conversation, task and turn lifecycle events.
- Retain stable identifiers and chronological timestamps.
- Produce simple session-level operational statistics.
- Support metadata-only research exports.

INVARIANTS
----------
- No raw prompts or assistant responses in event records.
- No API credentials or raw provider error messages.
- No database, filesystem writes or external services.
- No dependency on Streamlit or analytical inference.
- Event history remains independent of conversation resets.
"""

import json

from collections import Counter
from math import isfinite

from .conversation_state import utc_now


# ============================================================
# 1. EVENT SCHEMA
# ============================================================

EVENT_SCHEMA_VERSION = "1.0.0"

# Only explicitly approved technical metadata is retained.
# Do not copy arbitrary provider response objects into logs.

RESPONSE_METADATA_FIELDS = (
    "model",
    "latency_seconds",
    "time_to_first_token",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "finish_reason",
    "total_history_messages",
    "transmitted_history_messages",
    "omitted_history_messages",
    "transmitted_content_bytes",
    "context_reduced",
)


# ============================================================
# 2. RECORD APPLICATION EVENTS
# ============================================================

def record_event(
    events: list,
    state: dict,
    event_type: str,
    *,
    turn: dict | None = None,
    metadata: dict | None = None,
    error_type: str | None = None,
    http_status: int | None = None,
):
    """
    Append a structured lifecycle event.

    The caller supplies the current conversation state
    and, when applicable, the associated turn.

    The event recorder deliberately excludes conversational
    text, inference inputs and raw exception messages.
    """

    event = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "event_number": len(events) + 1,
        "timestamp": utc_now(),
        "event_type": event_type,

        "session_id": state["session_id"],

        "conversation_id": (
            turn["conversation_id"]
            if turn is not None
            else state["conversation_id"]
        ),

        "task_id": (
            turn["task_id"]
            if turn is not None
            else state["task_id"]
        ),

        "turn_id": (
            turn["turn_id"]
            if turn is not None
            else None
        ),

        "task_position": (
            turn["task_position"]
            if turn is not None
            else None
        ),

        "response_attempt": (
            turn.get("response_attempt_number")
            if turn is not None
            else None
        ),

        "error_type": error_type,
        "http_status": http_status,
    }

    # Preserve only approved scalar metadata fields.
    # Exclude unavailable and nonfinite measurements.

    if metadata is not None:

        for field in RESPONSE_METADATA_FIELDS:

            value = metadata.get(field)

            if not isinstance(
                value,
                (str, int, float, bool),
            ):
                continue

            if isinstance(value, float):

                if not isfinite(value):
                    continue

            event[field] = value

    events.append(event)

    return event


# ============================================================
# 3. SESSION-LEVEL OPERATIONAL STATISTICS
# ============================================================

def summarize_events(events: list) -> dict:
    """
    Aggregate operational events across the browser session.

    A successful response attempt includes normal completion
    and accepted token-limited completion.

    The success-rate denominator contains only attempts
    with a recorded terminal outcome.
    """

    counts = Counter(
        event["event_type"]
        for event in events
    )

    started = counts["response_attempt_started"]

    completed = counts["response_completed"]

    failed = counts["response_failed"]

    resolved = completed + failed

    return {

        "total_events": len(events),

        "conversations_started":
            counts["conversation_started"],

        "prompts_submitted":
            counts["prompt_submitted"],

        "response_attempts":
            started,

        "successful_attempts":
            completed,

        "failed_attempts":
            failed,

        "unresolved_attempts":
            started - resolved,

        "response_success_rate": (
            completed / resolved
            if resolved
            else None
        ),

        "retries":
            counts["response_retried"],

        "discarded_turns":
            counts["turn_discarded"],
    }


# ============================================================
# 4. METADATA-ONLY EXPORT
# ============================================================

def export_events(events: list) -> str:
    """
    Serialize captured lifecycle events for offline QA.

    Export does not include the conversation state or
    underlying user and assistant messages.
    """

    return json.dumps(
        {
            "schema_version": EVENT_SCHEMA_VERSION,
            "exported_at": utc_now(),
            "summary": summarize_events(events),
            "events": events,
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )