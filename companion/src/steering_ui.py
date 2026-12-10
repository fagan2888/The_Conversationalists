"""
Steering Companion presentation and QA diagnostics.

HIGH-LEVEL OVERVIEW
-------------------
This module translates stored steering inference results into
user-facing Streamlit components.

It provides two complementary views:

    Overview
        Presents detected steering tactics and, eventually,
        cumulative profiles, diagnostics, and recommendations.

    QA Diagnostics
        Exposes the numerical inputs, textual context,
        classifier outputs, and technical measurements
        associated with an individual user turn.

DATA FLOW
---------
steering_service.py
        |
        v
Stored analytical result in conversation state
        |
        +--> Overview
        |
        +--> Optional QA Diagnostics

DESIGN PRINCIPLES
-----------------
- Presentation only; never execute analytical inference.
- Display actual captured values rather than simulated results.
- Preserve the distinction between unavailable predictions
  and valid No Steering classifications.
- Keep developer diagnostics hidden by default.
- Allow inspection of earlier turns without changing state.
"""

import pandas as pd
import streamlit as st

from .conversation_state import current_task_turns


# ============================================================
# 1. HUMAN-READABLE TAXONOMY LABELS
# ============================================================

# Preserve the original classifier identifiers internally.
# Translate them into readable names only for presentation.

TACTIC_NAMES = {
    "goal_specification":
        "Goal Specification",

    "context_provision":
        "Context Provision",

    "requirements_constraints":
        "Requirements & Constraints",

    "clarification_elaboration":
        "Clarification & Elaboration",

    "correction_revision":
        "Correction & Revision",

    "approach_exploration_brainstorming":
        "Approach Exploration & Brainstorming",

    "verification_challenge":
        "Verification & Challenge",

    "collaborative_task_management":
        "Collaborative Task Management",
}


# ============================================================
# 2. BEHAVIORAL FEATURE DEFINITIONS
# ============================================================

# Human-readable explanations of the frozen numerical inputs.
# These are presentation descriptions, not feature calculations.

FEATURE_DEFINITIONS = {
    "prompt_char_count":
        "Characters in the current prompt, including whitespace.",

    "prompt_word_count":
        "Whitespace-delimited words in the current prompt.",

    "prompt_question_mark_count":
        "Number of literal question marks in the current prompt.",

    "prompt_digit_count":
        "Number of individual ASCII digits in the current prompt.",

    "prompt_list_marker_count":
        "Number of recognized line-initial list markers.",

    "prompt_has_code_fence":
        "Whether the current prompt contains triple backticks.",

    "previous_prompt_char_count":
        "Characters in the preceding user prompt.",

    "previous_prompt_word_count":
        "Words in the preceding user prompt.",

    "prompt_char_change":
        "Current minus previous prompt character count.",

    "prompt_word_change":
        "Current minus previous prompt word count.",

    "prompt_char_relative_change":
        "Character-count change divided by previous character count.",

    "prompt_word_relative_change":
        "Word-count change divided by previous word count.",

    "prompt_previous_jaccard":
        "Unique-word overlap between current and previous prompts.",

    "cumulative_prompt_chars":
        "Total prompt characters through the current task turn.",

    "cumulative_prompt_words":
        "Total prompt words through the current task turn.",

    "previous_response_char_count":
        "Characters in the preceding assistant response.",

    "previous_response_word_count":
        "Words in the preceding assistant response.",

    "previous_response_question_mark_count":
        "Question marks in the preceding assistant response.",

    "previous_response_digit_count":
        "ASCII digits in the preceding assistant response.",

    "previous_response_list_marker_count":
        "Recognized list markers in the preceding response.",

    "previous_response_has_code_fence":
        "Whether the preceding response contains triple backticks.",

    "previous_response_to_prompt_char_ratio":
        "Previous response characters divided by previous prompt characters.",

    "previous_response_to_prompt_word_ratio":
        "Previous response words divided by previous prompt words.",

    "current_prompt_to_previous_response_char_ratio":
        "Current prompt characters divided by previous response characters.",

    "current_prompt_to_previous_response_word_ratio":
        "Current prompt words divided by previous response words.",

    "previous_exchange_jaccard":
        "Unique-word overlap within the preceding exchange.",

    "current_prompt_previous_response_jaccard":
        "Unique-word overlap between current prompt and previous response.",

    "historical_assistant_gap_minutes":
        "Minutes between the two preceding assistant responses.",

    "n_prior_exchanges":
        "Number of completed preceding exchanges in the current task.",
}


# ============================================================
# 3. DISPLAY UTILITIES
# ============================================================

def format_number(value, decimals=3):
    """
    Format an analytical measurement for display.

    Missing values are displayed explicitly rather than being
    converted to zero. Formatting never modifies stored values.
    """

    if value is None or pd.isna(value):
        return "Unavailable"

    return f"{float(value):.{decimals}f}"


# ============================================================
# 4. USER-FACING STEERING OVERVIEW
# ============================================================

def render_overview(state: dict):
    """
    Render the latest steering classification for the active task.

    Starting a new analytical task resets this view, even though
    earlier conversation messages remain available to the LLM.
    """

    task_turns = current_task_turns(state)

    col_1, col_2 = st.columns(2)

    col_1.metric("Task", state["task_number"])
    col_2.metric("Task turns", len(task_turns))

    st.divider()

    st.markdown("**Latest Steering Behavior**")

    # Do not reuse the previous task's prediction when the
    # current analytical task has not yet received a prompt.
    if not task_turns:

        st.info(
            "Submit a prompt to begin steering analysis."
        )

    else:

        latest = task_turns[-1]

        analysis = latest.get("steering_analysis")

        if analysis is None:

            st.info(
                "Steering analysis is not yet available."
            )

        else:

            prediction = analysis.get("prediction", {})

            # Inference failure is not a negative prediction.
            # Never display failed analysis as No Steering.
            if prediction.get("inference_status") != "ok":

                st.warning(
                    "Steering classification is unavailable "
                    "for this turn."
                )

            elif prediction.get("no_steering"):

                st.info("No steering tactic detected.")

                # Advisory uncertainty is defined only for
                # valid No Steering classifications.
                if prediction.get("uncertain_no_steering"):

                    st.caption(
                        "Advisory: at least one category "
                        "is close to its classification threshold."
                    )

            else:

                # Multiple steering tactics may be present
                # simultaneously in the same user prompt.
                for tactic in prediction["tactics"]:

                    st.success(
                        TACTIC_NAMES.get(tactic, tactic)
                    )

    # --------------------------------------------------------
    # Reserved analytical components
    # --------------------------------------------------------

    # These placeholders will be progressively replaced by
    # actual frozen research outputs in subsequent milestones.

    st.divider()

    st.markdown("**Steering Profile**")

    st.caption(
        "Cumulative steering behavior and historical comparisons."
    )

    st.divider()

    st.markdown("**Steering Trajectory**")

    st.caption(
        "Longitudinal steering behavior within the current task."
    )

    st.divider()

    st.markdown("**Conversational Diagnostics**")

    st.caption(
        "DSAT, Aggravation, and behavioral patterns."
    )

    st.divider()

    st.markdown("**Suggested Next Step**")

    st.caption(
        "Evidence-informed guidance pending engine integration."
    )


# ============================================================
# 5. READ-ONLY QA DIAGNOSTICS
# ============================================================

def render_qa(state: dict):
    """
    Display the stored analytical inputs and outputs of a turn.

    The user can inspect previous turns across analytical tasks.
    Opening this view or selecting a turn does not trigger new
    LLM requests, feature extraction, or steering classification.
    """

    analyzed_turns = [
        turn
        for turn in state["turns"]
        if turn.get("steering_analysis") is not None
    ]

    if not analyzed_turns:

        st.info("No steering analysis has been captured yet.")
        return

    # Map stable turn identifiers to their underlying records.
    # The selector uses identities rather than mutable list
    # positions or potentially duplicated prompt text.
    turn_lookup = {
        turn["turn_id"]: turn
        for turn in analyzed_turns
    }

    turn_ids = list(reversed(turn_lookup))

    selected_id = st.selectbox(
        "Inspect conversation turn",
        options=turn_ids,
        format_func=lambda turn_id: (
            f"Conversation turn "
            f"{turn_lookup[turn_id]['conversation_position']}"
            f" · Task turn "
            f"{turn_lookup[turn_id]['task_position']}"
        ),
        key=f"qa_turn_{state['conversation_id']}",
    )

    turn = turn_lookup[selected_id]

    analysis = turn["steering_analysis"]

    prediction = analysis.get("prediction", {})

    # --------------------------------------------------------
    # 5.1 Turn identity and inference status
    # --------------------------------------------------------

    st.markdown("**Inference status**")

    status = prediction.get(
        "inference_status",
        "unavailable",
    )

    if status == "ok":

        st.success("Steering inference successful.")

    else:

        st.warning(
            f"Steering inference status: {status}"
        )

    with st.expander("Conversation state"):

        st.json({
            "session_id": state["session_id"],
            "conversation_id": state["conversation_id"],
            "task_id": turn["task_id"],
            "turn_id": turn["turn_id"],
            "conversation_position":
                turn["conversation_position"],
            "task_position": turn["task_position"],
            "user_submitted_at":
                turn["user_submitted_at"],
            "assistant_completed_at":
                turn["assistant_completed_at"],
            "turn_status": turn["status"],
            "analysis_captured_at":
                analysis.get("captured_at"),
        })

    # --------------------------------------------------------
    # 5.2 Prediction-time textual context
    # --------------------------------------------------------

    with st.expander("Prediction-time context"):

        st.caption("Original current prompt")

        # Use plain-text rendering so Markdown formatting
        # does not conceal whitespace or punctuation.
        st.text(turn["user_prompt"])

        st.caption("Prior exchanges available")

        st.write(
            prediction.get("n_prior_available", "Unavailable")
        )

        st.caption("Prior exchanges retained by classifier")

        st.write(
            prediction.get("n_prior_kept", "Unavailable")
        )

        st.caption("Formatted classifier history")

        context = analysis.get("context_snapshot", {})

        history_text = context.get("history_text", "")

        if history_text:
            st.text(history_text)
        else:
            st.caption("No formatted history available.")

        st.caption(
            "The target assistant response is excluded "
            "from prediction-time context."
        )

    # --------------------------------------------------------
    # 5.3 Numerical feature diagnostics
    # --------------------------------------------------------

    with st.expander("Behavioral features — 29 inputs"):

        features = analysis.get("features", {})

        if features:

            available = sum(
                not pd.isna(value)
                for value in features.values()
            )

            col_1, col_2 = st.columns(2)

            col_1.metric(
                "Available",
                available,
            )

            col_2.metric(
                "Missing",
                len(features) - available,
            )

            rows = []

            # Display the exact stored feature values in
            # frozen configuration order.
            for name, value in features.items():

                rows.append({
                    "Feature": name,
                    "Value": format_number(value),
                    "Definition": FEATURE_DEFINITIONS.get(
                        name, ""
                    ),
                })

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
            )

        else:

            st.caption("Feature measurements unavailable.")

    # --------------------------------------------------------
    # 5.4 Frozen classifier diagnostics
    # --------------------------------------------------------

    with st.expander(
        "Steering classification — 8 categories",
        expanded=True,
    ):

        if status == "ok":

            thresholds = analysis.get("thresholds", {})

            rows = []

            for label, display_name in TACTIC_NAMES.items():

                decision = prediction[f"pred_{label}"]

                rows.append({
                    "Tactic": display_name,
                    "Margin": format_number(
                        prediction[f"score_{label}"]
                    ),
                    "Probability": format_number(
                        prediction[f"prob_{label}"]
                    ),
                    "Threshold": format_number(
                        thresholds.get(label)
                    ),
                    "Detected": "Yes" if decision else "No",
                })

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
            )

            st.write(
                "Detected tactics:",
                prediction["n_tactics"],
            )

            st.write(
                "No Steering:",
                bool(prediction["no_steering"]),
            )

            st.write(
                "Uncertain No Steering:",
                bool(prediction["uncertain_no_steering"]),
            )

        else:

            st.caption(
                "No valid steering classification was produced."
            )

    # --------------------------------------------------------
    # 5.5 Performance diagnostics
    # --------------------------------------------------------

    with st.expander("Performance"):

        for name, elapsed in analysis.get(
            "timing_ms", {}
        ).items():

            st.write(
                f"{name.replace('_', ' ').title()}: "
                f"{format_number(elapsed)} ms"
            )

        initialization = analysis.get("initialization_ms")

        if initialization is not None:

            st.caption(
                f"One-time model initialization: "
                f"{format_number(initialization)} ms"
            )

        # The conversational LLM's performance is measured
        # independently of steering inference.
        metadata = turn.get("response_metadata") or {}

        st.divider()

        st.markdown("**Conversational LLM**")

        st.write(
            "Response latency:",
            format_number(
                metadata.get("latency_seconds")
            ),
            "seconds",
        )

        st.write(
            "Time to first text:",
            format_number(
                metadata.get("time_to_first_token")
            ),
            "seconds",
        )

        st.write(
            "Total tokens:",
            metadata.get("total_tokens", "Unavailable"),
        )

        st.write(
            "Returned model:",
            metadata.get("model", "Unavailable"),
        )

    # --------------------------------------------------------
    # 5.6 Research provenance
    # --------------------------------------------------------

    with st.expander("Research provenance"):

        for field in (
            "model_id",
            "bundle_version",
            "schema_version",
            "taxonomy_version",
            "configuration_version",
            "configuration_sha256",
            "calibration_status",
            "threshold_source",
        ):

            st.caption(
                field.replace("_", " ").title()
            )

            st.write(
                prediction.get(field, "Unavailable")
            )


# ============================================================
# 6. MAIN COMPANION PRESENTATION INTERFACE
# ============================================================

def render_steering_companion(
    state: dict,
    qa_enabled: bool = False,
):
    """
    Render the Companion with optional developer diagnostics.

    The QA tab is not created unless explicitly enabled.
    """

    st.subheader("Steering Companion")

    if qa_enabled:

        overview_tab, qa_tab = st.tabs([
            "Overview",
            "QA Diagnostics",
        ])

        with overview_tab:
            render_overview(state)

        with qa_tab:
            render_qa(state)

    else:

        render_overview(state)