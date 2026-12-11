"""
Conversational outcome presentation and QA diagnostics.

HIGH-LEVEL OVERVIEW
-------------------
Display the DSAT and Aggravation results already captured
during prediction-time analysis.

Two presentation functions are provided:

    render_outcome_overview()
        Compact user-facing outcome measurements.

    render_outcome_qa()
        Detailed inspection of detector inputs, decisions,
        measurement windows, and research provenance.

DATA FLOW
---------
dsat_service.py / aggravation.py
        |
        v
Stored analytical results in conversation state
        |
        v
outcome_ui.py
        |
        +--> Companion overview
        +--> Optional QA diagnostics

This module never executes inference or recalculates
Aggravation. Display formatting does not modify stored values.

The measurements describe model-detected expressed feedback,
not the user's actual emotional state or satisfaction.
"""

import streamlit as st

from .conversation_state import current_task_turns


# ============================================================
# 1. DISPLAY FORMATTING
# ============================================================

def _format(value):
    """Display measurements to three decimal places."""

    if value is None:
        return "Unavailable"

    return f"{float(value):.3f}"


# ============================================================
# 2. COMPACT USER-FACING OVERVIEW
# ============================================================

def render_outcome_overview(state: dict):
    """
    Render compact conversational outcome measurements.

    HIGH-LEVEL OVERVIEW
    -------------------
    Present the most recent stored DSAT and Aggravation
    measurements for the active analytical task.

    Detailed methodological explanations are accessible
    through metric tooltips rather than permanent captions.

    No measurements are recalculated during rendering.
    Missing observations remain distinct from zero.
    """

    task_turns = current_task_turns(state)

    st.markdown("**Conversational Outcomes**")

    if not task_turns:

        st.caption("Awaiting first prompt.")
        return

    latest = task_turns[-1]

    dsat = latest.get("dsat_analysis") or {}

    aggravation = latest.get(
        "aggravation_analysis"
    ) or {}

    # ========================================================
    # 1. RETRIEVE VALIDATED STORED MEASUREMENTS
    # ========================================================

    dsat_score = (
        dsat.get("dsat_score")
        if dsat.get("inference_status") == "ok"
        else None
    )

    aggravation_score = (
        aggravation.get("aggravation")
        if aggravation.get("aggravation_valid")
        else None
    )

    # ========================================================
    # 2. DISPLAY COMPACT SIDE-BY-SIDE METRICS
    # ========================================================

    dsat_column, aggravation_column = st.columns(
        2,
        gap="xsmall",
    )

    with dsat_column:

        st.metric(
            "DSAT",
            (
                f"{dsat_score:.3f}"
                if dsat_score is not None
                else "Unavailable"
            ),
            help=(
                "Detector-derived score for expressed "
                "dissatisfaction in the current user prompt. "
                "It is a restricted feedback signal, not "
                "a measure of actual user satisfaction. "
                "Absence of detected dissatisfaction does "
                "not establish satisfaction."
            ),
        )

    with aggravation_column:

        st.metric(
            "Aggravation",
            (
                f"{aggravation_score:.3f}"
                if aggravation_score is not None
                else "Unavailable"
            ),
            help=(
                "Mean of available DSAT scores across the "
                "current and immediately preceding user "
                "turns within the active task. This is a "
                "detector-derived measure, not an assessment "
                "of the user's emotional state."
            ),
        )

    # ========================================================
    # 3. COMPACT DETECTOR STATUS
    # ========================================================

    # Retain uncertainty and availability information.
    # Never interpret a negative detection as satisfaction.

    if dsat_score is None:

        st.caption("DSAT measurement unavailable.")

    elif dsat.get("dsat_pred") == 1:

        status = "Expressed dissatisfaction detected."

        if dsat.get("dsat_uncertain"):

            status += " Near threshold."

        st.caption(status)

    elif dsat.get("dsat_pred") == 0:

        status = "No dissatisfaction detected."

        if dsat.get("dsat_uncertain"):

            status += " Near threshold."

        st.caption(status)

    else:

        st.caption("DSAT classification unavailable.")

# ============================================================
# 3. READ-ONLY OUTCOME QA DIAGNOSTICS
# ============================================================

def render_outcome_qa(turn: dict):
    """
    Inspect stored outcome measurements for a selected turn.

    The existing QA turn selector determines which record is
    passed to this function. No additional inference occurs.
    """

    dsat = turn.get("dsat_analysis") or {}

    aggravation = turn.get("aggravation_analysis") or {}


    # ========================================================
    # 3.1 DSAT detector diagnostics
    # ========================================================

    with st.expander("DSAT detector"):

        if not dsat:

            st.caption("No DSAT analysis captured.")

        else:

            st.write(
                "Inference status:",
                dsat.get("inference_status", "Unavailable"),
            )

            st.write(
                "Signal status:",
                dsat.get("dsat_status", "Unavailable"),
            )

            if dsat.get("inference_status") == "ok":

                col_1, col_2 = st.columns(2)

                col_1.metric(
                    "DSAT score",
                    _format(dsat.get("dsat_score")),
                )

                col_2.metric(
                    "Threshold",
                    _format(dsat.get("threshold")),
                )

                st.write(
                    "Detected:",
                    dsat.get("dsat_pred"),
                )

                st.write(
                    "Uncertain:",
                    dsat.get("dsat_uncertain"),
                )

                st.write(
                    "Uncertainty half-width:",
                    _format(
                        dsat.get("uncertainty_half_width")
                    ),
                )

                # --------------------------------------------
                # Exact prediction-time text inputs
                # --------------------------------------------

                inputs = dsat.get("input_snapshot") or {}

                st.divider()

                st.markdown("**Detector inputs**")

                st.caption("Current user prompt")

                st.text(
                    inputs.get("user_prompt", "")
                )

                st.caption("Previous assistant response")

                previous_response = inputs.get(
                    "previous_response",
                    "",
                )

                if previous_response:

                    st.text(previous_response)

                else:

                    st.caption(
                        "Empty response context "
                        "(task-opening condition)."
                    )

                st.caption(
                    f"Previous turn ID: "
                    f"{inputs.get('previous_turn_id')}"
                )

                # --------------------------------------------
                # Performance and research provenance
                # --------------------------------------------

                st.divider()

                st.markdown("**Model and performance**")

                st.json({
                    "model_id": dsat.get("model_id"),
                    "detector_version":
                        dsat.get("detector_version"),
                    "method": dsat.get("dsat_method"),
                    "captured_at": dsat.get("captured_at"),
                })

                for name, elapsed in dsat.get(
                    "timing_ms", {}
                ).items():

                    st.write(
                        f"{name.replace('_', ' ').title()}: "
                        f"{_format(elapsed)} ms"
                    )

                st.caption(
                    "One-time detector initialization: "
                    f"{_format(dsat.get('initialization_ms'))} ms"
                )

            else:

                st.warning("DSAT inference unavailable.")

                st.caption(
                    f"Error type: "
                    f"{dsat.get('error_type', 'Unavailable')}"
                )


    # ========================================================
    # 3.2 Aggravation measurement diagnostics
    # ========================================================

    with st.expander("Aggravation measurement"):

        if not aggravation:

            st.caption("No Aggravation analysis captured.")

        elif aggravation.get("measurement_status") == "failed":

            st.warning("Aggravation calculation failed.")

            st.caption(
                f"Error type: "
                f"{aggravation.get('error_type', 'Unavailable')}"
            )

        else:

            st.metric(
                "Aggravation",
                _format(aggravation.get("aggravation")),
            )

            # --------------------------------------------
            # Exact measurement window
            # --------------------------------------------

            st.write(
                "Definition:",
                aggravation.get("definition"),
            )

            st.write(
                "Window positions:",
                aggravation.get("window_positions"),
            )

            st.write(
                "Observed signals:",
                aggravation.get("aggravation_n_observed"),
            )

            st.write(
                "Window complete:",
                aggravation.get(
                    "aggravation_window_complete"
                ),
            )

            st.write(
                "Measurement valid:",
                aggravation.get("aggravation_valid"),
            )

            # --------------------------------------------
            # Intermediate calculation
            # --------------------------------------------

            st.divider()

            st.markdown("**Calculation**")

            # Missing observations remain explicitly missing.
            # They are not represented as numeric zeros.
            positions = aggravation.get(
                "window_positions", []
            )

            scores = aggravation.get(
                "window_scores", []
            )

            for position, score in zip(positions, scores):

                st.write(
                    f"Turn {position}: {_format(score)}"
                )

            numerator = aggravation.get("numerator")

            denominator = aggravation.get("denominator")

            st.write(
                "Numerator:",
                _format(numerator),
            )

            st.write(
                "Denominator:",
                denominator,
            )

            if aggravation.get("aggravation_valid"):

                st.code(
                    f"{_format(numerator)} / {denominator}"
                    f" = {_format(aggravation['aggravation'])}",
                    language="text",
                )

            else:

                st.caption(
                    "Insufficient observed signals."
                )

            # --------------------------------------------
            # Measurement provenance
            # --------------------------------------------

            st.divider()

            st.json({
                "measure_version":
                    aggravation.get("measure_version"),
                "signal_status":
                    aggravation.get("signal_status"),
                "window_turn_ids":
                    aggravation.get("window_turn_ids"),
                "captured_at":
                    aggravation.get("captured_at"),
            })

            st.caption(
                "Calculation latency: "
                f"{_format(aggravation.get('calculation_ms'))} ms"
            )