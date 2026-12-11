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

EVENT_SCHEMA_VERSION = "1.3.0"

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
    "truncated_history_messages",
    "transmitted_content_bytes",
    "context_reduced",
    "context_budget_exceeded",
    "augmentation_requested",
    "augmentation_acknowledged",
    "augmentation_instruction_bytes",
    "augmentation_contract_version",
    "augmentation_contract_status",
    "augmentation_suppression_reason",
)

# ============================================================
# 2. RECORD APPLICATION EVENTS
# ============================================================

# ============================================================
# AUGMENTATION PROVENANCE
# ============================================================

def export_augmentation_metadata(turn):
    """
    Construct a compact metadata-only augmentation record.

    Responsibilities
    ----------------
    - Preserve the submitted augmentation configuration.
    - Retain recommendation and tactic identities.
    - Identify the exact prepared instruction by its SHA-256.
    - Exclude raw conversational and instruction text.
    - Return independent records suitable for event logging
      and research serialization.

    Missing augmentation records remain unavailable rather
    than being retrospectively classified as Advisory mode.
    """
    from hashlib import sha256

    if turn is None:
        return None

    snapshot = turn.get("augmentation_analysis")

    if not isinstance(snapshot, dict):
        return None

    instruction = snapshot.get("instruction", "")
    instruction_bytes = instruction.encode("utf-8")

    return {
        "augmentation_version": snapshot.get(
            "augmentation_version"
        ),
        "mode": snapshot.get("mode"),
        "status": snapshot.get("status"),
        "task_id": snapshot.get("task_id"),
        "task_position": snapshot.get("task_position"),
        "source_position": snapshot.get("source_position"),
        "recommendation_engine_version": snapshot.get(
            "recommendation_engine_version"
        ),
        "recommendation_ids": list(
            snapshot.get("recommendation_ids", [])
        ),
        "recommendation_groups": [
            {
                "recommendation_id": group.get(
                    "recommendation_id"
                ),
                "role": group.get("role"),
                "target_tactics": list(
                    group.get("target_tactics", [])
                ),
            }
            for group in snapshot.get(
                "recommendation_groups", []
            )
        ],
        "target_tactics": list(
            snapshot.get("target_tactics", [])
        ),
        "instruction_groups": [
            list(group)
            for group in snapshot.get("instruction_groups", [])
        ],
        "instruction_bytes": len(instruction_bytes),
        "instruction_sha256": (
            sha256(instruction_bytes).hexdigest()
            if instruction_bytes
            else None
        ),
        "recommendation_intelligence": snapshot.get(
            "recommendation_intelligence"
        ),
        "guidance_source": snapshot.get("guidance_source"),
        "contextual_augmentation_version": snapshot.get(
            "contextual_augmentation_version"
        ),
    }


def export_latest_augmentation_attempt(turn):
    """
    Export metadata from the latest recorded response attempt.

    Failed attempts may contain augmentation diagnostics even
    when completed response metadata is unavailable.

    Never attribute metadata from an earlier attempt to a
    subsequently initiated retry.
    """
    attempt = turn.get("last_augmentation_attempt")

    if not isinstance(attempt, dict):
        return None

    if attempt.get("response_attempt_number") != turn.get(
        "response_attempt_number"
    ):
        return None

    return {
        "response_attempt_number": attempt.get(
            "response_attempt_number"
        ),
        "augmentation_requested": attempt.get(
            "augmentation_requested"
        ),
        "augmentation_acknowledged": attempt.get(
            "augmentation_acknowledged"
        ),
        "augmentation_instruction_bytes": attempt.get(
            "augmentation_instruction_bytes"
        ),
        "augmentation_contract_version": attempt.get(
            "augmentation_contract_version"
        ),
        "augmentation_contract_status": attempt.get(
            "augmentation_contract_status"
        ),
        "augmentation_suppression_reason": attempt.get(
            "augmentation_suppression_reason"
        ),
    }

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
        # Submission-time augmentation provenance.
        # Preserve this independently of the retained turn.
        "augmentation": export_augmentation_metadata(turn),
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