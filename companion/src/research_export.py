"""
Consolidated analytical and operational research export.

HIGH-LEVEL OVERVIEW
-------------------
Serialize existing prediction-time analytical records and
recommendation decisions for offline research and application QA.

DATA FLOW
---------
Captured conversation state
    + session lifecycle events
    -> approved analytical fields
    -> normalized JSON-compatible values
    -> versioned research export.

ARCHITECTURAL RESPONSIBILITIES
------------------------------
- Consolidate existing measurements without recalculating them.
- Preserve conversation, task and turn relationships.
- Include opening and adaptive recommendation decisions.
- Preserve recommendation selection and presentation separately.
- Normalize NumPy values and missing measurements for JSON.
- Exclude raw conversational text and textual model inputs.

INVARIANTS
----------
- No new classifier inference.
- No new recommendation selection.
- No external API requests.
- No modification of conversation state.
- No filesystem writes.
- No rounding of analytical measurements.
- Missing measurements remain missing, not zero.
- Export scope is the current conversation, including its tasks.

PRIVACY
-------
This export excludes raw user prompts, assistant responses,
classifier textual context and raw provider exceptions.

Frozen recommendation decisions may contain published guidance
and historical evidence descriptions. These originate from the
operational recommendation library, not the live conversation.

Derived behavioral measurements, identifiers and timestamps
may still be sensitive. This is not an anonymous dataset.
"""

import json

from collections.abc import Mapping
from math import isfinite

import numpy as np
import pandas as pd

from .conversation_state import utc_now

from .steering_profile import STEERING_LABELS

from .event_log import (
    RESPONSE_METADATA_FIELDS,
    summarize_events,
    export_augmentation_metadata,
    export_latest_augmentation_attempt,
)
from .contextual_service import export_contextual_metadata


# ============================================================
# 1. EXPORT SCHEMA
# ============================================================

RESEARCH_EXPORT_VERSION = "1.3.0"

# Preserve stable turn identity and lifecycle measurements
# without copying conversational text.

TURN_FIELDS = (
    "turn_id",
    "conversation_id",
    "task_id",
    "conversation_position",
    "task_position",
    "user_submitted_at",
    "assistant_completed_at",
    "status",
    "response_attempt_number",
)


# Shared provenance fields are included when present in
# the captured analytical record.

PROVENANCE_FIELDS = (
    "model_id",
    "bundle_version",
    "schema_version",
    "taxonomy_version",
    "configuration_version",
    "configuration_sha256",
    "detector_version",
    "measure_version",
    "calibration_status",
    "threshold_source",
    "captured_at",
    "error_type",
)


# Preserve the frozen classifier's observed outputs.
# The canonical taxonomy supplies the eight label names.

STEERING_PREDICTION_FIELDS = (
    "inference_status",
    "tactics",
    "n_tactics",
    "no_steering",
    "uncertain_no_steering",
    "n_prior_available",
    "n_prior_kept",
    *PROVENANCE_FIELDS,
    *(
        f"{prefix}_{label}"
        for label in STEERING_LABELS
        for prefix in ("pred", "score", "prob")
    ),
)


DSAT_FIELDS = (
    "inference_status",
    "dsat_status",
    "dsat_method",
    "dsat_score",
    "dsat_pred",
    "dsat_uncertain",
    "threshold",
    "dsat_threshold",
    "uncertainty_band",
    "initialization_ms",
    "timing_ms",
    *PROVENANCE_FIELDS,
)


AGGRAVATION_FIELDS = (
    "measurement_status",
    "aggravation",
    "aggravation_valid",
    "aggravation_probability",
    "aggravation_n_observed",
    "aggravation_window_complete",
    "window_positions",
    "window_scores",
    "window_complete",
    "numerator",
    "denominator",
    "definition",
    "window",
    "min_observed_turns",
    "calculation_ms",
    *PROVENANCE_FIELDS,
)


CONTEXT_FIELDS = (
    "policy",
    "total_messages",
    "transmitted_messages",
    "omitted_messages",
    "truncated_messages",
    "total_history_messages",
    "transmitted_history_messages",
    "omitted_history_messages",
    "truncated_history_messages",
    "context_reduced",
    "context_budget_exceeded",
    "transmitted_content_bytes",
)


RECOMMENDATION_FIELDS = (
    "engine_version",
    "task_id",
    "task_seed",
    "position",
    "guidance_for_position",
    "status",
    "captured_at",
    "observation",
    "decision",
    "messages",
    "selected_ids",
    "displayed_ids",
    "first_displayed_at",
    "blocked_position",
)


# ============================================================
# 2. JSON NORMALIZATION
# ============================================================

def _json_value(value):
    """
    Convert captured analytical values into standard JSON types.

    NumPy scalars and arrays occur naturally in model outputs.
    Nonfinite numerical values represent unavailable measurements
    and are exported as JSON null rather than invalid NaN tokens.
    """

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, np.generic):
        return _json_value(value.item())

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())

    if isinstance(value, float):
        return value if isfinite(value) else None

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, Mapping):

        return {
            str(key): _json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            _json_value(item)
            for item in value
        ]

    # Reject unexpected types explicitly rather than converting
    # arbitrary objects into potentially sensitive text.

    raise TypeError(
        f"Unsupported research export type: "
        f"{type(value).__name__}"
    )


def _select_fields(record, fields):
    """
    Copy explicitly approved fields from an existing record.

    Missing fields remain absent. An unavailable component
    remains None rather than becoming a fabricated observation.
    """

    if record is None:
        return None

    return {
        field: _json_value(record[field])
        for field in fields
        if field in record
    }


def _numeric_mapping(record):
    """
    Export numerical feature, threshold or timing dictionaries.

    Do not include arbitrary string-valued metadata in these
    numerical measurement collections.
    """

    if record is None:
        return None

    result = {}

    for key, value in record.items():

        if (
            value is None
            or value is pd.NA
            or isinstance(
                value,
                (int, float, bool, np.number, np.bool_),
            )
        ):

            result[str(key)] = _json_value(value)

    return result


# ============================================================
# 3. STEERING ANALYSIS EXPORT
# ============================================================

def _export_steering(analysis):
    """
    Export captured classifier measurements and provenance.

    Deliberately exclude context_snapshot and other textual
    inference inputs.
    """

    if analysis is None:
        return None

    return {

        **_select_fields(
            analysis,
            (
                "captured_at",
                "error_type",
                "initialization_ms",
            ),
        ),

        "features": _numeric_mapping(
            analysis.get("features")
        ),

        "thresholds": _numeric_mapping(
            analysis.get("thresholds")
        ),

        "timing_ms": _numeric_mapping(
            analysis.get("timing_ms")
        ),

        "prediction": _select_fields(
            analysis.get("prediction"),
            STEERING_PREDICTION_FIELDS,
        ),
    }


# ============================================================
# 4. RECOMMENDATION EXPORT
# ============================================================

def _export_recommendation(record):
    """
    Preserve an existing frozen recommendation decision.

    Opening decisions use position zero. Adaptive decisions
    follow the observed task turn and provide guidance for
    the subsequent prompt.

    The decision contains frozen policy diagnostics, including
    eligibility, evidence, candidates and selection details.

    The live recommendation engine receives tactic observations,
    not raw conversational text.
    """

    return _select_fields(
        record,
        RECOMMENDATION_FIELDS,
    )


# ============================================================
# 5. TURN-LEVEL EXPORT
# ============================================================

def _export_turn(turn):
    """
    Consolidate independently captured analytical components.

    Failed, unavailable and unresolved observations are
    retained rather than silently excluded.
    """
    return {
        **_select_fields(
            turn,
            TURN_FIELDS,
        ),
        "steering_analysis": _export_steering(
            turn.get("steering_analysis")
        ),
        "dsat_analysis": _select_fields(
            turn.get("dsat_analysis"),
            DSAT_FIELDS,
        ),
        "aggravation_analysis": _select_fields(
            turn.get("aggravation_analysis"),
            AGGRAVATION_FIELDS,
        ),
        "recommendation_analysis": _export_recommendation(
            turn.get("recommendation_analysis")
        ),
        "response_metadata": _select_fields(
            turn.get("response_metadata"),
            RESPONSE_METADATA_FIELDS,
        ),
        "llm_context_metadata": _select_fields(
            turn.get("llm_context_metadata"),
            CONTEXT_FIELDS,
        ),
        # Prompt augmentation captured at submission.
        "augmentation_analysis": export_augmentation_metadata(
            turn
        ),

        # Latest attempt metadata, including failed responses.
        "last_augmentation_attempt": (
            export_latest_augmentation_attempt(turn)
        ),
        "contextual_analysis": export_contextual_metadata(turn),
    }


# ============================================================
# 6. CONVERSATION-LEVEL EXPORT
# ============================================================

def build_research_export(
    state: dict,
    events: list,
) -> dict:
    """
    Build a read-only analytical snapshot of the conversation.

    Includes every retained turn across all analytical tasks,
    captured opening decisions and associated lifecycle events.

    Events belonging to earlier conversations are excluded
    from this export. The existing session event export remains
    available for cross-conversation operational analysis.
    """

    conversation_id = state["conversation_id"]

    # Retain chronological turn order and stable identities.

    turns = [
        _export_turn(turn)
        for turn in state["turns"]
    ]

    # Opening recommendations are stored separately because
    # they precede the first submitted prompt of each task.

    openings = [

        _export_recommendation(record)

        for record in state.get(
            "recommendation_openings",
            {},
        ).values()
    ]

    # Keep operational history scoped to the same conversation
    # as the captured analytical measurements.

    conversation_events = [

        event

        for event in events

        if (
            event["conversation_id"]
            == conversation_id
        )
    ]

    # Count observed task identities from retained turns and
    # opening records, including the current analytical task.

    task_ids = {state["task_id"]}

    task_ids.update(
        turn["task_id"]
        for turn in turns
    )

    task_ids.update(
        record["task_id"]
        for record in openings
    )

    task_ids.update(
        event["task_id"]
        for event in conversation_events
        if event.get("task_id") is not None
    )

    return {

        "schema_version": RESEARCH_EXPORT_VERSION,

        "exported_at": utc_now(),

        "export_scope": "current_conversation",

        "privacy_mode": "metadata_only",
        # Distinguish synthetic QA records from live
        # conversational research observations.

        "data_origin": state.get(
            "data_origin",
            "live",
        ),

        "synthetic_scenario": state.get(
            "synthetic_scenario"
        ),

        "synthetic_exposure_policy": state.get(
            "synthetic_exposure_policy"
        ),
        "conversation": {

            "session_id": state["session_id"],

            "conversation_id": conversation_id,

            "created_at": state["created_at"],

            "active_task_id": state["task_id"],

            "active_task_number": state["task_number"],
        },

        "summary": {

            "n_tasks": len(task_ids),

            "n_retained_turns": len(turns),

            "n_completed_turns": sum(
                turn["status"] == "complete"
                for turn in turns
            ),

            "n_steering_records": sum(
                turn["steering_analysis"] is not None
                for turn in turns
            ),

            "n_dsat_records": sum(
                turn["dsat_analysis"] is not None
                for turn in turns
            ),

            "n_aggravation_records": sum(
                turn["aggravation_analysis"] is not None
                for turn in turns
            ),

            "n_opening_recommendation_records": len(
                openings
            ),

            "n_adaptive_recommendation_records": sum(
                turn["recommendation_analysis"] is not None
                for turn in turns
            ),

            "operational": summarize_events(
                conversation_events
            ),
        },

        "opening_recommendations": openings,

        "turns": turns,

        "events": _json_value(conversation_events),
    }


# ============================================================
# 7. JSON SERIALIZATION
# ============================================================

def export_research_json(state: dict, events: list) -> str:
    """
    Serialize the metadata-only research export as compact JSON.

    Preserve all analytical records, recommendation diagnostics,
    provenance and numerical precision. Remove only unnecessary
    serialization whitespace.
    """
    return json.dumps(
        build_research_export(state, events),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

# ============================================================
# FULL CONVERSATION DIAGNOSTIC EXPORT
# ============================================================

DIAGNOSTIC_EXPORT_VERSION = "1.1.0"

def build_diagnostic_export(state, events):
    """
    Construct a full diagnostic snapshot of the current conversation.

    Unlike the metadata-only research export, this intentionally
    includes retained conversational text and complete captured
    analytical records.

    Responsibilities
    ----------------
    - Preserve original user prompts and assistant responses.
    - Preserve prediction-time analytical context.
    - Preserve exact augmentation instructions.
    - Preserve future contextual recommendation inputs and outputs.
    - Retain the existing operational and analytical summaries.

    Privacy
    -------
    This export is explicitly sensitive and must be requested
    by the user. It is not anonymized.

    Export conversation records rather than the complete
    Streamlit session state, environment or provider client.
    API credentials and unrelated session resources are not
    included by the application.

    No inference or recommendation recomputation is performed.
    """
    payload = build_research_export(state, events)

    payload["privacy_mode"] = "full_conversation"
    payload["diagnostic_export_version"] = (
        DIAGNOSTIC_EXPORT_VERSION
    )

    # Replace restricted turn projections with the complete
    # retained records, including any future contextual analysis.
    payload["turns"] = _json_value(state["turns"])

    # Preserve complete captured opening recommendation records.
    payload["opening_recommendations"] = _json_value(
        list(state.get("recommendation_openings", {}).values())
    )

    return payload


def export_diagnostic_json(state, events):
    """
    Serialize a full diagnostic snapshot as strict compact JSON.

    Reuse the existing numerical normalization utilities so
    NumPy values and missing analytical measurements remain
    compatible with JSON serialization.
    """
    return json.dumps(
        build_diagnostic_export(state, events),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )