"""
Live conversational steering recommendation adapter.

HIGH-LEVEL OVERVIEW
-------------------
Connect captured steering classifications to the frozen
recommendation policy developed in notebook 3.4.2.

DATA FLOW
---------
Conversation state
    -> canonical classifier labels
    -> published tactic bitmask
    -> frozen recommendation engine
    -> captured recommendation decision
    -> separately recorded display history

ARCHITECTURAL RESPONSIBILITIES
------------------------------
- Establish a reproducible seed for each analytical task.
- Generate opening and adaptive recommendations.
- Preserve original engine decisions across Streamlit reruns.
- Retain complete recommendation diagnostics for future QA.
- Record exposure separately from recommendation selection.
- Keep recommendation failures independent of ordinary chat.

SCIENTIFIC INVARIANTS
---------------------
- Never fabricate an unavailable steering observation.
- Never skip missing positions in the frozen engine.
- Never incorporate future prompts or assistant responses
  into recommendation selection.
- Never treat selection probability as expected user benefit.
- Never share mutable recommendation state across sessions.

The service reconstructs the engine from captured observations
and display history when a new completed turn requires a
decision. Ordinary UI reruns reuse captured decisions.
"""

import hashlib

from copy import deepcopy

from .conversation_state import (
    current_task_turns,
    utc_now,
)

from .steering_profile import STEERING_LABELS

from .benchmark_service import TACTIC_CODES

from .recommendation_engine import (
    ENGINE_VERSION,
    load_engine,
)


# ============================================================
# 1. PUBLISHED TACTIC ENCODING
# ============================================================

# Preserve the exact tactic ordering used by the operational
# recommendation library.

TACTIC_ORDER = (
    "GOAL",
    "CTX",
    "REQ",
    "CLA",
    "REV",
    "APX",
    "VER",
    "CTM",
)

TACTIC_BITS = {
    tactic: 1 << position
    for position, tactic in enumerate(TACTIC_ORDER)
}

NO_STEERING_MASK = 0

UNAVAILABLE_MASK = -1


def encode_prediction(prediction):
    """
    Translate a captured steering classification into the
    published recommendation-engine input contract.

    An unavailable prediction is not a valid zero mask.
    """

    prediction = prediction or {}

    if prediction.get("inference_status") != "ok":

        return {
            "tactic_bitmask": UNAVAILABLE_MASK,
            "prediction_available": False,
            "uncertain_no_steering": False,
        }

    labels = prediction["tactics"]

    if not isinstance(labels, (list, tuple)):

        raise ValueError(
            "Expected a collection of steering labels."
        )

    if len(labels) != len(set(labels)):

        raise ValueError(
            "Duplicate steering tactic."
        )

    unknown = set(labels) - set(STEERING_LABELS)

    if unknown:

        raise ValueError(
            f"Unknown steering tactics: {unknown}"
        )

    mask = 0

    for label in labels:

        mask |= TACTIC_BITS[
            TACTIC_CODES[label]
        ]

    no_steering = bool(
        prediction["no_steering"]
    )

    uncertain = bool(
        prediction["uncertain_no_steering"]
    )

    if no_steering != (mask == NO_STEERING_MASK):

        raise ValueError(
            "Inconsistent No Steering classification."
        )

    if uncertain and mask != NO_STEERING_MASK:

        raise ValueError(
            "Uncertain No Steering requires a zero mask."
        )

    return {
        "tactic_bitmask": mask,
        "prediction_available": True,
        "uncertain_no_steering": uncertain,
    }


# ============================================================
# 2. REPRODUCIBLE TASK SEEDS
# ============================================================

def seed_for_task(task_id):
    """
    Derive a stable integer seed from the unique task identity.

    Unlike Python's built-in hash(), SHA-256 remains stable
    across interpreter restarts.
    """

    digest = hashlib.sha256(
        f"steering-companion:{task_id}".encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )


# ============================================================
# 3. NORMALIZED PRESENTATION MESSAGES
# ============================================================

def opening_messages(decision):
    """Normalize the frozen opening message for presentation."""

    return [
        {
            "role": "opening",
            "recommendation_id":
                decision["recommendation_id"],
            "message":
                decision["message"],
            "pattern":
                decision["pattern"],
            "selection_probability":
                decision["selection_probability"],
        }
    ]


def adaptive_messages(decision):
    """
    Normalize selected primary and supplementary messages.

    Preserve the exact published recommendation wording.
    Do not ask a language model to paraphrase or select it.
    """

    messages = []

    for role in ("primary", "supplementary"):

        selected = decision["selection"][role]

        if selected is None:

            continue

        candidate = selected["candidate"]

        messages.append({

            "role": role,

            "recommendation_id":
                selected["recommendation_id"],

            "message":
                candidate["recommendation"],

            "target_tactics":
                list(candidate["target_tactics"]),

            "supporting_rule_ids":
                list(candidate["supporting_rule_ids"]),

            "selected_rule_id":
                selected["rule_id"],

            "selection_probability": (
                selected["selected_primary_probability"]
                if role == "primary"
                else selected["sampling_probability"]
            ),
        })

    return messages


# ============================================================
# 4. CAPTURED DECISION RECORDS
# ============================================================

def _make_record(
    task_id,
    seed,
    position,
    status,
    *,
    decision=None,
    messages=None,
    observation=None,
    blocked_position=None,
):
    """
    Capture an immutable selection decision and an initially
    empty exposure record.

    Exposure fields may be updated only when messages are
    presented in the application.
    """

    return {

        "engine_version": ENGINE_VERSION,

        "task_id": task_id,

        # Decimal representation preserves large integer
        # identity when records are later exported as JSON.
        "task_seed": str(seed),

        "position": position,

        "guidance_for_position": (
            position + 1
            if status == "ready"
            else None
        ),

        "status": status,

        "captured_at": utc_now(),

        "observation": deepcopy(observation),

        "decision": deepcopy(decision),

        "messages": deepcopy(messages or []),

        "selected_ids": [
            message["recommendation_id"]
            for message in (messages or [])
        ],

        "displayed_ids": [],

        "first_displayed_at": {},

        "blocked_position": blocked_position,
    }


def record_display(record, recommendation_ids):
    """
    Register recommendations actually presented by the UI.

    Repeated rendering is idempotent. First-display timestamps
    must not be overwritten by ordinary Streamlit reruns.
    """

    if record["status"] != "ready":

        raise ValueError(
            "No recommendation decision is available."
        )

    requested = set(recommendation_ids)

    selected = set(record["selected_ids"])

    if not requested.issubset(selected):

        raise ValueError(
            "Cannot display an unselected recommendation."
        )

    for recommendation_id in requested:

        if recommendation_id not in record["first_displayed_at"]:

            record["first_displayed_at"][
                recommendation_id
            ] = utc_now()

    previously_displayed = set(
        record["displayed_ids"]
    )

    all_displayed = previously_displayed | requested

    # Preserve the original primary/supplementary ordering.
    record["displayed_ids"] = [
        recommendation_id
        for recommendation_id in record["selected_ids"]
        if recommendation_id in all_displayed
    ]

    return record["displayed_ids"]


# ============================================================
# 5. OPENING GUIDANCE
# ============================================================

def _opening_record(state):
    """
    Create opening guidance once for the active task.

    Opening selection is independent of whether the user
    subsequently views the recommendation.
    """

    task_id = state["task_id"]

    openings = state.setdefault(
        "recommendation_openings",
        {},
    )

    if task_id in openings:

        return openings[task_id]

    seed = seed_for_task(task_id)

    engine = load_engine(seed=seed)

    decision = engine.get_opening_guidance()

    record = _make_record(
        task_id,
        seed,
        position=0,
        status="ready",
        decision=decision,
        messages=opening_messages(decision),
    )

    openings[task_id] = record

    return record


# ============================================================
# 6. ADAPTIVE RECOMMENDATION SYNCHRONIZATION
# ============================================================

def synchronize_recommendations(state):
    """
    Return the recommendation decision for the active task.

    Opening guidance applies to the first prompt.
    A decision after Turn n applies to Turn n+1.

    Only completed conversational exchanges are processed.
    Unresolved or discarded exchanges do not produce advice.

    On a new completed turn, reconstruct the frozen engine
    using captured prior observations and actual exposures.

    On ordinary UI reruns, return the stored decision without
    rebuilding or resampling the engine.
    """

    task_id = state["task_id"]

    seed = seed_for_task(task_id)

    turns = current_task_turns(state)

    if not turns:

        return _opening_record(state)

    latest = turns[-1]

    # Do not offer next-prompt guidance while the current
    # assistant response remains unresolved.
    if latest["status"] != "complete":

        return None

    positions = [
        turn["task_position"]
        for turn in turns
    ]

    if positions != list(
        range(1, len(turns) + 1)
    ):

        raise ValueError(
            "Nonconsecutive task positions."
        )

    if any(
        turn["status"] != "complete"
        for turn in turns
    ):

        raise ValueError(
            "Unresolved earlier conversational exchange."
        )

    # The decision already exists. Do not select again.
    existing = latest.get(
        "recommendation_analysis"
    )

    if existing is not None:

        return existing

    # --------------------------------------------------------
    # 6.1 Reconstruct the independent task engine
    # --------------------------------------------------------

    engine = load_engine(seed=seed)

    opening = (
        state.get("recommendation_openings", {})
        .get(task_id)
    )

    if opening is not None:

        replayed_opening = engine.get_opening_guidance()

        if (
            replayed_opening["recommendation_id"]
            != opening["selected_ids"][0]
        ):

            raise ValueError(
                "Opening decision replay mismatch."
            )

        # The published engine records opening exposure only
        # if the application actually presented the opening.
        if opening["displayed_ids"]:

            engine.record_opening_display()

    blocked_position = None

    # --------------------------------------------------------
    # 6.2 Replay preceding turns and process the latest
    # --------------------------------------------------------

    for turn in turns:

        position = turn["task_position"]

        prior = turn.get(
            "recommendation_analysis"
        )

        if blocked_position is not None:

            # A missing classification prevents subsequent
            # valid advancement under the frozen policy.
            if prior is None:

                turn["recommendation_analysis"] = _make_record(
                    task_id,
                    seed,
                    position,
                    status="blocked_by_missing_history",
                    blocked_position=blocked_position,
                )

            continue

        analysis = turn.get(
            "steering_analysis"
        ) or {}

        observation = encode_prediction(
            analysis.get("prediction")
        )

        decision = engine.process_turn(
            position=position,
            **observation,
        )

        status = decision["status"]

        messages = (
            adaptive_messages(decision)
            if status == "ready"
            else []
        )

        if status == "classification_unavailable":

            blocked_position = position

        if prior is not None:

            # Confirm that rebuilding the engine reproduces
            # its previously captured message selection.
            replayed_ids = [
                message["recommendation_id"]
                for message in messages
            ]

            if (
                prior["status"] != status
                or prior["selected_ids"] != replayed_ids
            ):

                raise ValueError(
                    f"Recommendation replay mismatch at "
                    f"Turn {position}."
                )

            # Restore actual historical exposure before
            # selecting recommendations for the next turn.
            if status == "ready":

                engine.record_display(
                    position=position,
                    recommendation_ids=prior["displayed_ids"],
                )

        else:

            turn["recommendation_analysis"] = _make_record(
                task_id,
                seed,
                position,
                status=status,
                decision=decision,
                messages=messages,
                observation=observation,
                blocked_position=blocked_position,
            )

    return latest["recommendation_analysis"]