"""
Context-aware steering recommendation intelligence.

Construct compact semantic reasoning inputs from the frozen
historical recommendation policy and recent conversation.

Preserve historical decisions, task boundaries, candidate
identities and evidence semantics while independently bounding
the contextual reasoning request.
"""

import json
from math import isfinite

from .conversation_state import current_task_turns


# ============================================================
# 1. CONTEXTUAL REASONING CONFIGURATION
# ============================================================

CONTEXTUAL_VERSION = "1.0.0"

MAX_CONTEXTUAL_EXCHANGES = 2
MAX_USER_BYTES = 600
MAX_ASSISTANT_BYTES = 900

MAX_CONTEXTUAL_CANDIDATES = 6
MAX_CANDIDATE_MESSAGE_BYTES = 250

MAX_PAYLOAD_BYTES = 6000
MAX_CONTEXTUAL_SUGGESTIONS = 2


# ============================================================
# 2. COMPACT SERIALIZATION AND TEXT BUDGETING
# ============================================================

def compact_json(value):
    """Serialize a reasoning payload without formatting overhead."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def payload_size(value):
    """Measure actual UTF-8 bytes of the serialized payload."""
    return len(compact_json(value).encode("utf-8"))


def bounded_text(text, limit):
    """Retain message boundaries while enforcing a UTF-8 budget."""
    if not isinstance(text, str):
        raise TypeError("Expected conversational text.")

    encoded = text.encode("utf-8")

    if len(encoded) <= limit:
        return text, False

    marker = "\n[...]\n"
    marker_bytes = len(marker.encode("utf-8"))

    if limit <= marker_bytes:
        raise ValueError("Text budget is too small.")

    available = limit - marker_bytes
    head_bytes = available // 2
    tail_bytes = available - head_bytes

    head = encoded[:head_bytes].decode(
        "utf-8", errors="ignore"
    )

    tail = encoded[-tail_bytes:].decode(
        "utf-8", errors="ignore"
    )

    return head + marker + tail, True


def finite_score(value):
    """Normalize available historical evidence priorities."""
    if value is None:
        return None

    score = float(value)

    if not isfinite(score):
        return None

    return round(score, 3)


# ============================================================
# 3. RECENT CONVERSATIONAL CONTEXT
# ============================================================

def build_recent_context(state):
    """
    Construct bounded context from completed exchanges.

    Never include unresolved exchanges or previous tasks.
    Preserve both sides of each retained exchange.
    """
    turns = current_task_turns(state)

    if not turns:
        return []

    if any(turn["status"] != "complete" for turn in turns):
        raise ValueError(
            "Contextual reasoning requires completed exchanges."
        )

    context = []

    for turn in turns[-MAX_CONTEXTUAL_EXCHANGES:]:
        prompt, prompt_truncated = bounded_text(
            turn["user_prompt"],
            MAX_USER_BYTES,
        )

        response, response_truncated = bounded_text(
            turn["assistant_response"],
            MAX_ASSISTANT_BYTES,
        )

        context.append({
            "position": turn["task_position"],
            "user": prompt,
            "assistant": response,
            "user_truncated": prompt_truncated,
            "assistant_truncated": response_truncated,
        })

    return context


# ============================================================
# 4. COMPACT HISTORICAL CANDIDATES
# ============================================================

def compact_candidate(candidate, baseline_role=None):
    """
    Reduce historical candidates to essential reasoning inputs.

    Evidence priorities are not probabilities of intervention
    success. Preserve the distinction between primary eligibility
    and alternative-only evidence.
    """
    primary_eligible = bool(candidate["primary_eligible"])

    if primary_eligible:
        rule_id = candidate.get("best_primary_rule_id")
        score = candidate.get("best_primary_score")
        score_type = "primary"
    else:
        rule_id = candidate.get("best_supporting_rule_id")
        score = candidate.get("best_supporting_score")
        score_type = "supporting"

    rule = candidate.get("rule_details", {}).get(rule_id, {})

    message, _ = bounded_text(
        candidate["recommendation"],
        MAX_CANDIDATE_MESSAGE_BYTES,
    )

    return {
        "id": candidate["recommendation_id"],
        "tactics": list(candidate["target_tactics"]),
        "message": message,
        "baseline_role": baseline_role,
        "primary_eligible": primary_eligible,
        "score": finite_score(score),
        "score_type": score_type,
        "rule_id": rule_id,
        "mechanism": rule.get("mechanism"),
        "evidence": rule.get("evidence_qualification"),
    }


def candidate_priority(candidate):
    """Rank historical candidates within evidence groups."""
    score = candidate["score"]

    return (
        not candidate["primary_eligible"],
        -(score if score is not None else float("-inf")),
        candidate["id"],
    )


def tactic_signature(candidate):
    """Identify equivalent target combinations."""
    return tuple(sorted(candidate["tactics"]))


def build_candidate_pool(record):
    """
    Preserve baseline selections and add diverse alternatives.

    Do not alter the captured historical recommendation record.
    """
    decision = record.get("decision") or {}
    candidates = decision.get("candidates") or {}

    baseline_roles = {
        message["recommendation_id"]: message["role"]
        for message in record.get("messages", [])
    }

    compact = {
        candidate_id: compact_candidate(
            candidate,
            baseline_roles.get(candidate_id),
        )
        for candidate_id, candidate in candidates.items()
    }

    pool = []

    # Preserve the original baseline selection order.
    for candidate_id in record.get("selected_ids", []):
        if candidate_id not in compact:
            raise ValueError(
                "Baseline selection missing from candidate pool."
            )

        pool.append(compact[candidate_id])

    used_ids = {candidate["id"] for candidate in pool}
    used_signatures = {
        tactic_signature(candidate)
        for candidate in pool
    }

    ranked = sorted(
        compact.values(),
        key=candidate_priority,
    )

    # First pass: prioritize distinct steering behaviors.
    for candidate in ranked:
        if len(pool) >= MAX_CONTEXTUAL_CANDIDATES:
            break

        signature = tactic_signature(candidate)

        if (
            candidate["id"] in used_ids
            or signature in used_signatures
        ):
            continue

        pool.append(candidate)
        used_ids.add(candidate["id"])
        used_signatures.add(signature)

    # Second pass: fill remaining candidate capacity.
    for candidate in ranked:
        if len(pool) >= MAX_CONTEXTUAL_CANDIDATES:
            break

        if candidate["id"] in used_ids:
            continue

        pool.append(candidate)
        used_ids.add(candidate["id"])

    return pool


# ============================================================
# 5. CONTEXTUAL REASONING REQUEST
# ============================================================

def build_contextual_request(state, record):
    """
    Construct an independently bounded contextual LLM payload.

    Opening recommendations remain historically informed.
    Return None when contextual reasoning is not applicable.
    """
    if not record or record.get("status") != "ready":
        return None

    turns = current_task_turns(state)

    if not turns:
        return None

    if any(turn["status"] != "complete" for turn in turns):
        return None

    position = turns[-1]["task_position"]

    # Validate task and recommendation-position boundaries.
    if (
        record.get("task_id") != state["task_id"]
        or record.get("position") != position
        or record.get("guidance_for_position") != position + 1
    ):
        return None

    context = build_recent_context(state)
    candidates = build_candidate_pool(record)

    if not candidates:
        return None

    decision = record.get("decision") or {}

    payload = {
        "version": CONTEXTUAL_VERSION,
        "position": position,
        "guidance_for_position": position + 1,
        "context": context,
        "omitted_exchanges": len(turns) - len(context),
        "eligible_candidate_count": len(
            decision.get("candidates") or {}
        ),
        "candidates": candidates,
    }

    # Preserve the most recent exchange and baseline candidates.
    while (
        payload_size(payload) > MAX_PAYLOAD_BYTES
        and len(payload["context"]) > 1
    ):
        payload["context"].pop(0)
        payload["omitted_exchanges"] += 1

    while (
        payload_size(payload) > MAX_PAYLOAD_BYTES
        and payload["candidates"]
        and payload["candidates"][-1]["baseline_role"] is None
        and len(payload["candidates"]) > 1
    ):
        payload["candidates"].pop()

    if payload_size(payload) > MAX_PAYLOAD_BYTES:
        return None

    return payload
