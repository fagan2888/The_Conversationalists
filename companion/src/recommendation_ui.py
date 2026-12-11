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


# ============================================================
# 1. USER-FACING GUIDANCE
# ============================================================

def render_recommendations(record):
    """
    Render compact, evidence-informed steering guidance.

    HIGH-LEVEL OVERVIEW
    -------------------
    Prioritize actionable recommendations within the
    height-constrained Companion workspace.

    Primary and supplementary messages remain visible
    without additional user interaction.

    Methodological explanations are progressively disclosed
    through a popover rather than permanent scaffolding.

    INVARIANTS
    ----------
    - Preserve the exact published recommendation wording.
    - Render only the recommendations selected by the engine.
    - Record presentation separately from selection.
    - Never claim that historical associations establish
      causal intervention effectiveness.
    """

    # ========================================================
    # 1. RECOMMENDATION AVAILABILITY
    # ========================================================

    if record is None:

        st.markdown("**Suggested Next Step**")

        st.caption("Awaiting current response.")

        return

    position = record["position"]

    heading = (
        "Starting Your Task"
        if position == 0
        else "Suggested Next Step"
    )

    st.markdown(f"**{heading}**")

    status = record["status"]

    if status != "ready":

        st.caption(
            "Guidance unavailable. Continue chatting normally."
        )

        if status == "blocked_by_missing_history":

            st.caption(
                "Start a new task to restore guidance."
            )

        return

    messages = record["messages"]

    if not messages:

        st.caption(
            "No specific suggestion for this turn."
        )

        return

    # ========================================================
    # 2. COMPACT RECOMMENDATION CARDS
    # ========================================================

    for message in messages:

        role = message["role"]

        with st.container(
            border=True,
            gap="xxsmall",
        ):

            if role == "primary":

                st.caption("PRIMARY SUGGESTION")

            elif role == "supplementary":

                st.caption("ADDITIONAL SUGGESTION")

            # Do not add another heading for opening
            # guidance. The section title already identifies
            # its purpose.

            # Render the original published recommendation
            # without paraphrasing or modifying its content.

            st.markdown(message["message"])

        # Preserve the original exposure-recording contract.
        # Both recommendations are actually rendered rather
        # than hidden inside collapsed expanders.

        record_display(
            record,
            [message["recommendation_id"]],
        )

    # ========================================================
    # 3. OPTIONAL EXPLANATION
    # ========================================================

    # Keep methodological context accessible without
    # consuming permanent vertical space.

    with st.popover(
        "Why these suggestions?",
        icon=":material/info:",
    ):

        if position == 0:

            st.markdown(
                "Opening guidance is selected using "
                "historical opening-prompt patterns and "
                "their associations with Aggravation."
            )

        else:

            st.markdown(
                "These suggestions are selected using "
                "your observed steering patterns and "
                "historical associations with subsequent "
                "Aggravation."
            )

            for message in messages:

                tactics = message.get(
                    "target_tactics",
                    [],
                )

                if tactics:

                    role_label = (
                        "Primary"
                        if message["role"] == "primary"
                        else "Additional"
                    )

                    st.caption(
                        f"{role_label} suggestion targets: "
                        f"{', '.join(tactics)}"
                    )

        st.caption(
            "Optional guidance, not a guaranteed improvement. "
            "Historical associations do not establish "
            "causal recommendation effectiveness."
        )

# ============================================================
# MOBILE CONVERSATION GUIDANCE
# ============================================================

def render_mobile_guidance(record):
    """
    Present compact next-prompt guidance above the mobile
    conversation composer.

    HIGH-LEVEL OVERVIEW
    -------------------
    Display the opening or primary adaptive recommendation
    without requiring navigation to the analytical workspace.

    Supplementary recommendations remain accessible through
    the full Companion Overview.

    DATA FLOW
    ---------
    Captured recommendation decision
        -> select opening or primary message
        -> render original published wording
        -> record actual presentation.

    INVARIANTS
    ----------
    - No new recommendation selection.
    - No modification of published recommendation wording.
    - No exposure recorded for hidden supplementary messages.
    - No model inference or external API requests.
    """

    if record is None:
        return

    if record["status"] != "ready":
        return

    messages = record.get("messages", [])

    # Only present the opening or primary recommendation
    # in the compact conversational workspace.

    message = next(
        (
            item
            for item in messages
            if item["role"] in ("opening", "primary")
        ),
        None,
    )

    if message is None:
        return

    # Retrieve the published target tactic codes.

    if message["role"] == "opening":

        targets = [
            code.strip()
            for code in message.get("pattern", "").split("+")
            if code.strip()
        ]

        heading = "Opening suggestion"

    else:

        targets = message.get("target_tactics", [])

        heading = "Suggested next step"

    # Render a compact card directly above the composer.

    with st.container(
        border=True,
        gap="xxsmall",
    ):

        if targets:
            st.caption(
                f"{heading} · {' + '.join(targets)}"
            )
        else:
            st.caption(heading)

        st.markdown(message["message"])

    # Record only the recommendation actually presented
    # in this workspace. Do not mark the supplementary
    # recommendation as displayed.

    record_display(
        record,
        [message["recommendation_id"]],
    )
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