"""
Contextual recommendation validation and lifecycle management.

Preserve frozen historical decisions while maintaining a separate,
cached contextual presentation record for each completed turn.

Historical evidence is attached programmatically. Model-generated
suggestions never inherit empirical evidence from another tactic.
"""

from copy import deepcopy

from .conversation_state import current_task_turns, utc_now
from .contextual_recommendations import (
    CONTEXTUAL_VERSION,
    MAX_CONTEXTUAL_SUGGESTIONS,
    build_contextual_request,
)
from .contextual_provider import (
    TACTIC_CODES,
    reason_about_recommendations,
)
from .recommendation_service import synchronize_recommendations


# ============================================================
# 1. CONFIGURATION
# ============================================================

HISTORICAL = "historical"
CONTEXTUAL = "contextual"

CONTEXTUAL_ENGINE_VERSION = (
    f"contextual-recommendation-{CONTEXTUAL_VERSION}"
)

MAX_MESSAGE_BYTES = 600
MAX_REASON_BYTES = 800

SUGGESTION_FIELDS = {
    "source", "candidate_id", "tactics", "message", "reason",
}


# ============================================================
# 2. STRUCTURAL AND PROVENANCE VALIDATION
# ============================================================

def validate_contextual_output(payload, response):
    """
    Validate model output against the exact supplied candidate pool.

    Enforce tactic identities, candidate attribution, output size,
    uniqueness and source-specific evidence restrictions.

    An empty suggestion list is a valid suppression decision.
    Semantic usefulness remains subject to live qualitative QA.
    """
    if not isinstance(response, dict):
        raise ValueError("Invalid response object.")

    if set(response) != {"suggestions"}:
        raise ValueError("Unexpected response fields.")

    suggestions = response["suggestions"]

    if (
        not isinstance(suggestions, list)
        or len(suggestions) > MAX_CONTEXTUAL_SUGGESTIONS
    ):
        raise ValueError("Invalid suggestion count.")

    candidates = {
        candidate["id"]: candidate
        for candidate in payload["candidates"]
    }

    validated = []
    used_candidates = set()
    used_tactics = set()
    used_messages = set()

    for suggestion in suggestions:
        if not isinstance(suggestion, dict):
            raise ValueError("Invalid suggestion object.")

        if set(suggestion) != SUGGESTION_FIELDS:
            raise ValueError("Unexpected suggestion fields.")

        source = suggestion["source"]
        candidate_id = suggestion["candidate_id"]
        tactics = suggestion["tactics"]

        if source not in ("historical", "generated"):
            raise ValueError("Unknown recommendation source.")

        if not isinstance(candidate_id, str):
            raise ValueError("Invalid candidate identity.")

        if (
            not isinstance(tactics, list)
            or not tactics
            or any(
                not isinstance(code, str)
                or code not in TACTIC_CODES
                for code in tactics
            )
            or len(set(tactics)) != len(tactics)
        ):
            raise ValueError("Invalid tactic combination.")

        normalized_tactics = [
            code for code in TACTIC_CODES if code in tactics
        ]

        signature = tuple(normalized_tactics)

        if signature in used_tactics:
            raise ValueError("Duplicate tactic combination.")

        message = suggestion["message"]
        reason = suggestion["reason"]

        for value, limit in (
            (message, MAX_MESSAGE_BYTES),
            (reason, MAX_REASON_BYTES),
        ):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value.encode("utf-8")) > limit
            ):
                raise ValueError("Invalid recommendation text.")

        message_key = " ".join(message.casefold().split())

        if message_key in used_messages:
            raise ValueError("Duplicate recommendation wording.")

        evidence = None

        if source == "historical":
            if candidate_id not in candidates:
                raise ValueError("Unknown historical candidate.")

            if candidate_id in used_candidates:
                raise ValueError("Repeated historical candidate.")

            candidate = candidates[candidate_id]

            if set(candidate["tactics"]) != set(tactics):
                raise ValueError("Historical tactic mismatch.")

            # Evidence originates exclusively from the supplied
            # candidate, never from model-generated scores.
            evidence = deepcopy(candidate)
            used_candidates.add(candidate_id)

        elif candidate_id:
            raise ValueError(
                "Generated suggestion cannot claim a candidate ID."
            )

        validated.append({
            "source": source,
            "source_candidate_id": candidate_id or None,
            "target_tactics": normalized_tactics,
            "message": message.strip(),
            "reason": reason.strip(),
            "historical_evidence": evidence,
        })

        used_tactics.add(signature)
        used_messages.add(message_key)

    return validated


# ============================================================
# 3. CONTEXTUAL PRESENTATION RECORD
# ============================================================

def make_contextual_record(baseline, suggestions):
    """
    Create a presentation-compatible record independent of the
    frozen recommendation engine.

    Primary and supplementary roles represent contextual ranking,
    not the historical policy's primary-selection eligibility.
    """
    position = baseline["position"]
    messages = []

    for index, suggestion in enumerate(suggestions):
        messages.append({
            **deepcopy(suggestion),
            "role": (
                "primary" if index == 0 else "supplementary"
            ),
            "recommendation_id": (
                f"CONTEXTUAL-{position}-{index + 1}"
            ),
        })

    return {
        "engine_version": CONTEXTUAL_ENGINE_VERSION,
        "historical_engine_version": baseline.get("engine_version"),
        "guidance_source": CONTEXTUAL,
        "task_id": baseline["task_id"],
        "position": position,
        "guidance_for_position": position + 1,
        "captured_at": utc_now(),
        "status": "ready",
        "messages": messages,
        "selected_ids": [
            message["recommendation_id"]
            for message in messages
        ],
        "displayed_ids": [],
        "first_displayed_at": {},
    }


# ============================================================
# 4. ACTIVE RECOMMENDATION SYNCHRONIZATION
# ============================================================

def synchronize_active_recommendations(
    state,
    intelligence=HISTORICAL,
):
    """
    Resolve the recommendation record for the selected mode.

    The historical engine remains the foundation and fallback.
    Contextual inference occurs at most once per completed turn,
    even when Streamlit reruns or the selected mode changes.

    Opening and synthetic guidance never invoke the hosted LLM.
    """
    baseline = synchronize_recommendations(state)

    if (
        intelligence != CONTEXTUAL
        or state.get("data_origin") == "synthetic"
        or not baseline
        or baseline.get("status") != "ready"
        or baseline["position"] == 0
    ):
        return baseline

    turns = current_task_turns(state)

    if not turns or turns[-1]["status"] != "complete":
        return baseline

    turn = turns[-1]

    if "contextual_analysis" in turn:
        existing = turn["contextual_analysis"]
        return existing.get("presentation") or baseline

    # Reserve a record before requesting inference. Repeated
    # reruns must not repeatedly consume hosted LLM resources.
    analysis = {
        "version": CONTEXTUAL_VERSION,
        "captured_at": utc_now(),
        "status": "preparing",
        "provider": None,
        "presentation": None,
        "fallback_reason": None,
        "error_type": None,
    }

    turn["contextual_analysis"] = analysis

    try:
        payload = build_contextual_request(state, baseline)

        provider_result = reason_about_recommendations(payload)
        analysis["provider"] = provider_result

        if provider_result["status"] != "parsed":
            analysis["status"] = "fallback"
            analysis["fallback_reason"] = provider_result["status"]
            return baseline

        suggestions = validate_contextual_output(
            payload,
            provider_result["response"],
        )

        presentation = make_contextual_record(
            baseline,
            suggestions,
        )

        analysis["presentation"] = presentation
        analysis["status"] = (
            "ready" if suggestions else "suppressed"
        )

        # An empty presentation is deliberately retained.
        # Suppression must not resurrect generic guidance.
        return presentation

    except Exception as exc:
        analysis["status"] = "fallback"
        analysis["fallback_reason"] = "validation_or_preparation_failed"
        analysis["error_type"] = type(exc).__name__
        return baseline


# ============================================================
# 5. SUBMISSION-TIME RECORD LOOKUP
# ============================================================

def captured_active_record(state, intelligence=HISTORICAL):
    """
    Retrieve an already captured recommendation without inference.

    Used at prompt submission to preserve the exact displayed
    guidance and prevent retrospective recommendation selection.
    """
    turns = current_task_turns(state)

    if not turns:
        return state.get(
            "recommendation_openings", {}
        ).get(state["task_id"])

    latest = turns[-1]

    if latest["status"] != "complete":
        return None

    baseline = latest.get("recommendation_analysis")

    if intelligence == CONTEXTUAL:
        analysis = latest.get("contextual_analysis") or {}

        if analysis.get("status") in ("ready", "suppressed"):
            presentation = analysis.get("presentation")

            if presentation is not None:
                return presentation

    return baseline


# ============================================================
# 6. METADATA-ONLY CONTEXTUAL EXPORT
# ============================================================

def export_contextual_metadata(turn):
    """
    Export contextual decision provenance without generated text.

    Full diagnostic exports retain the exact request and output.
    Metadata-only exports retain identities, evidence scores and
    approved operational measurements.
    """
    analysis = turn.get("contextual_analysis")

    if not analysis:
        return None

    provider = analysis.get("provider") or {}
    presentation = analysis.get("presentation") or {}

    # Explicit allowlist of permitted provider metadata.
    # Exclude arbitrary future fields from metadata-only exports.
    provider_metadata = provider.get("metadata")

    allowed_fields = (
        "requested",
        "acknowledged",
        "payload_bytes",
        "reasoning_payload_bytes",
        "input_content_bytes",
        "latency_seconds",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "finish_reason",
        "error_code",
        "error_category",
    )

    restricted_metadata = (
        {
            field: deepcopy(provider_metadata[field])
            for field in allowed_fields
            if field in provider_metadata
        }
        if isinstance(provider_metadata, dict)
        else None
    )

    messages = []

    for message in presentation.get("messages", []):
        evidence = message.get("historical_evidence") or {}

        messages.append({
            "recommendation_id": message["recommendation_id"],
            "role": message["role"],
            "source": message["source"],
            "source_candidate_id": message["source_candidate_id"],
            "target_tactics": list(message["target_tactics"]),
            "historical_score": evidence.get("score"),
            "historical_score_type": evidence.get("score_type"),
            "historical_rule_id": evidence.get("rule_id"),
            "historical_primary_eligible": evidence.get(
                "primary_eligible"
            ),
        })

    return {
        "version": analysis.get("version"),
        "captured_at": analysis.get("captured_at"),
        "status": analysis.get("status"),
        "fallback_reason": analysis.get("fallback_reason"),
        "error_type": analysis.get("error_type"),
        "provider_status": provider.get("status"),
        "provider_version": provider.get("provider_version"),
        "model": provider.get("model"),
        "provider_error_type": provider.get("error_type"),
        "http_status": provider.get("http_status"),
        "provider_metadata": restricted_metadata,
        "messages": messages,
        "displayed_ids": list(
            presentation.get("displayed_ids", [])
        ),
        "first_displayed_at": deepcopy(
            presentation.get("first_displayed_at", {})
        ),
    }