"""
Recommendation presentation for the Steering Companion.

HIGH-LEVEL OVERVIEW
-------------------
Render captured opening and adaptive recommendations.

Responsibilities:
- Present the exact published recommendation wording.
- Distinguish primary and supplementary guidance.
- Record messages when presented.
- Expose technical evidence through developer diagnostics.
- Preserve chat availability when recommendations are missing.

No classifier inference, LLM generation or recommendation
selection takes place inside the rendering functions.
"""

import streamlit as st

from .recommendation_service import record_display
from .benchmark_service import TACTIC_CODES
from .conversation_state import current_task_turns
from .ui_theme import render_tactic_labels

# ============================================================
# 1. USER-FACING GUIDANCE
# ============================================================

# Translate recommendation tactic codes into the canonical
# taxonomy identifiers expected by the existing label renderer.

TACTIC_IDS_BY_CODE = {
    code: label
    for label, code in TACTIC_CODES.items()
}


# ------------------------------------------------------------
# 1.1 Shared recommendation presentation helpers
# ------------------------------------------------------------

def recommendation_tactic_labels(message):
    """
    Resolve recommendation tactics into canonical taxonomy IDs.

    Opening recommendations store a combined pattern string.
    Adaptive recommendations store explicit target tactic codes.
    Both representations use the same branded label renderer.
    """
    if message.get("role") == "opening":
        codes = [
            code.strip()
            for code in message.get("pattern", "").split("+")
        ]
    else:
        codes = message.get("target_tactics", [])

    return list(dict.fromkeys(
        TACTIC_IDS_BY_CODE[code]
        for code in codes
        if code in TACTIC_IDS_BY_CODE
    ))


def recommendation_provenance(message):
    """
    Return the user-facing provenance label, when applicable.

    Historical evidence and generated recommendations must
    remain distinguishable.
    """
    source = message.get("source")

    if source == "historical":
        return "Personalized"

    if source == "generated":
        return "LLM-generated"

    return None


def is_historical_fallback(record, intelligence, turn):
    """
    Identify an actual contextual-to-historical fallback.

    An intentional Historical selection is not a fallback.
    Opening guidance and valid contextual suppression are
    also excluded.

    This helper inspects captured records without initiating
    inference or modifying recommendation state.
    """
    if intelligence != "contextual":
        return False

    if record is None or turn is None:
        return False

    if record.get("position", 0) == 0:
        return False

    if record.get("guidance_source", "historical") != "historical":
        return False

    if record.get("task_id") != turn.get("task_id"):
        return False

    if record.get("position") != turn.get("task_position"):
        return False

    analysis = turn.get("contextual_analysis") or {}

    return analysis.get("status") == "fallback"


def render_guidance_source(record, state, intelligence):
    """
    Explain when contextual guidance has fallen back to the
    frozen historical recommendation engine.
    """
    if state is None:
        return

    task_turns = current_task_turns(state)
    latest = task_turns[-1] if task_turns else None

    if is_historical_fallback(record, intelligence, latest):
        st.caption(
            "Historical guidance — contextual recommendations "
            "are temporarily unavailable."
        )


def render_recommendation_card(message):
    """
    Render the same recommendation identity, provenance,
    taxonomy tags and wording across workspace layouts.
    """
    role_labels = {
        "opening": "OPENING SUGGESTION",
        "primary": "PRIMARY SUGGESTION",
        "supplementary": "ADDITIONAL SUGGESTION",
    }

    role = message.get("role")
    heading = role_labels.get(role, "SUGGESTION")

    provenance = recommendation_provenance(message)

    if provenance:
        heading += f" · {provenance}"

    with st.container(
        border=True,
        gap="xxsmall",
    ):
        st.caption(heading)

        labels = recommendation_tactic_labels(message)

        if labels:
            render_tactic_labels(
                labels,
                TACTIC_CODES,
            )

        # Contextual wording is generated text. Present it as
        # text rather than interpreting it as Markdown or HTML.
        if provenance:
            st.text(message["message"])
        else:
            st.markdown(message["message"])


# ------------------------------------------------------------
# 1.2 Desktop recommendation presentation
# ------------------------------------------------------------

def render_recommendations(
    record,
    *,
    state=None,
    intelligence="historical",
):
    """
    Render captured recommendations in the Companion Overview.

    Record exposure only after a recommendation is actually
    rendered. Presentation must not perform model inference.
    """
    if record is None:
        st.markdown("**Suggested Next Step**")
        st.caption("Awaiting current response.")
        return None

    position = record["position"]

    heading = (
        "Starting Your Task"
        if position == 0
        else "Suggested Next Step"
    )

    st.markdown(f"**{heading}**")

    render_guidance_source(
        record,
        state,
        intelligence,
    )

    status = record["status"]

    if status == "suppressed":
        st.caption("No additional steering suggestion is needed.")
        return record

    if status != "ready":
        st.caption(
            "Guidance unavailable. Continue chatting normally."
        )

        if status == "blocked_by_missing_history":
            st.caption("Start a new task to restore guidance.")

        return None

    messages = record.get("messages", [])

    if not messages:
        st.caption("No additional steering suggestion is needed.")
        return record

    for message in messages:
        render_recommendation_card(message)

        record_display(
            record,
            [message["recommendation_id"]],
        )

    # Keep methodological explanations accessible without
    # permanently occupying the compact Companion workspace.
    with st.popover(
        "Why these suggestions?",
        icon=":material/info:",
    ):
        if position == 0:
            st.markdown(
                "Opening guidance is selected using historical "
                "opening-prompt patterns and their associations "
                "with Aggravation."
            )

        elif record.get("guidance_source") == "contextual":
            st.markdown(
                "Suggestions are selected or generated using "
                "recent conversational context and available "
                "historical recommendation candidates."
            )

            for message in messages:
                role = message.get("role", "suggestion").title()
                provenance = recommendation_provenance(message)

                heading = role

                if provenance:
                    heading += f" · {provenance}"

                st.caption(heading)

                reason = message.get("reason")

                if reason:
                    st.text(reason)

                evidence = message.get("historical_evidence")

                if evidence:
                    st.caption(
                        f"Historical candidate: "
                        f"{evidence.get('id', 'Unavailable')}"
                    )

                    mechanism = evidence.get("mechanism")

                    if mechanism:
                        st.caption(f"Mechanism: {mechanism}")

                    score = evidence.get("score")

                    if score is not None:
                        st.caption(
                            f"Evidence score: {score:.3f} "
                            f"({evidence.get('score_type', 'unknown')})"
                        )

                    qualification = evidence.get("evidence")

                    if qualification:
                        st.caption(qualification)

                elif message.get("source") == "generated":
                    st.caption(
                        "Generated recommendation; no direct "
                        "historical evidence is attributed."
                    )

        else:
            st.markdown(
                "These suggestions use your observed steering "
                "patterns and historical associations with "
                "subsequent Aggravation."
            )

            for message in messages:
                targets = message.get("target_tactics", [])

                if targets:
                    role = message.get("role", "suggestion").title()

                    st.caption(
                        f"{role} targets: {', '.join(targets)}"
                    )

        st.caption(
            "Optional guidance, not a guaranteed improvement. "
            "Historical associations do not establish causal "
            "recommendation effectiveness."
        )

    return record


# ------------------------------------------------------------
# 1.3 Mobile recommendation presentation
# ------------------------------------------------------------

def render_mobile_guidance(
    record,
    *,
    state=None,
    intelligence="historical",
):
    """
    Present captured next-prompt guidance above the mobile
    conversation composer.

    Use the same recommendation cards and taxonomy labels as
    the desktop workspace. Record only actual presentation.
    """
    if record is None:
        return None

    render_guidance_source(
        record,
        state,
        intelligence,
    )

    if record["status"] == "suppressed":
        st.caption("No additional steering suggestion is needed.")
        return record

    if record["status"] != "ready":
        return None

    messages = record.get("messages", [])

    if not messages:
        st.caption("No additional steering suggestion is needed.")
        return record

    for message in messages:
        render_recommendation_card(message)

        record_display(
            record,
            [message["recommendation_id"]],
        )

    return record

# ============================================================
# 2. DEVELOPER DIAGNOSTICS
# ============================================================

def render_recommendation_qa(record):
    """
    Inspect recommendation identity, selection and exposure.

    Read stored decision records without generating new
    recommendations or altering display history.
    """

    with st.expander("Recommendation engine"):

        if record is None:

            st.caption(
                "No recommendation decision was captured."
            )

            return

        st.json({

            "engine_version":
                record["engine_version"],

            "task_id":
                record["task_id"],

            "task_seed":
                record["task_seed"],

            "position":
                record["position"],

            "guidance_for_position":
                record["guidance_for_position"],

            "status":
                record["status"],

            "selected_ids":
                record["selected_ids"],

            "displayed_ids":
                record["displayed_ids"],

            "first_displayed_at":
                record["first_displayed_at"],

            "captured_at":
                record["captured_at"],

            "blocked_position":
                record["blocked_position"],

            "observation":
                record["observation"],
        })

        decision = record["decision"]

        if decision is None:

            return

        # Opening guidance has its own selection policy.
        if record["position"] == 0:

            st.write(
                "Opening selection probability:",
                f"{decision['selection_probability']:.3f}",
            )

            return

        st.metric(
            "Eligible rules",
            len(decision["eligible_rules"]),
        )

        st.metric(
            "Distinct candidate messages",
            len(decision["candidates"]),
        )

        for message in record["messages"]:

            st.markdown(
                f"**{message['role'].title()} recommendation**"
            )

            st.write(message["message"])

            st.write(
                "Recommendation ID:",
                message["recommendation_id"],
            )

            st.write(
                "Target tactics:",
                ", ".join(message["target_tactics"]),
            )

            st.write(
                "Selected supporting rule:",
                message["selected_rule_id"],
            )

            st.write(
                "Supporting rules:",
                message["supporting_rule_ids"],
            )

            st.write(
                "Selection probability:",
                f"{message['selection_probability']:.3f}",
            )

        primary = decision["selection"]["primary"]

        if primary is not None:

            rows = []

            for recommendation_id, score, probability in zip(
                primary["primary_shortlist_ids"],
                primary["primary_shortlist_scores"],
                primary["primary_shortlist_probabilities"],
            ):

                rows.append({

                    "Recommendation": recommendation_id,

                    "Evidence score":
                        f"{score:.3f}",

                    "Sampling probability":
                        f"{probability:.3f}",
                })

            st.markdown("**Primary shortlist**")

            st.dataframe(
                rows,
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "Selection probabilities describe the frozen "
            "sampling policy, not the likelihood of user benefit."
        )