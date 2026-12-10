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
    Display the latest outcomes for the active analytical task.

    Keep this overview compact to preserve vertical space.
    Detailed evidence is available through Developer QA Mode.
    """

    st.markdown("**Conversational Outcomes**")

    task_turns = current_task_turns(state)

    # A new task must not inherit earlier task measurements.
    if not task_turns:

        st.caption(
            "Available after the first submitted prompt."
        )

        return

    latest = task_turns[-1]

    dsat = latest.get("dsat_analysis") or {}

    aggravation = latest.get("aggravation_analysis") or {}

    # --------------------------------------------------------
    # 2.1 Determine measurement availability
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 2.2 Display compact outcome measurements
    # --------------------------------------------------------

    col_1, col_2 = st.columns(2)

    col_1.metric(
        "DSAT",
        _format(dsat_score),
        help=(
            "Model-derived score for expressed dissatisfaction "
            "in the current user prompt."
        ),
    )

    col_2.metric(
        "Aggravation",
        _format(aggravation_score),
        help=(
            "Mean observed DSAT score across the current "
            "and immediately preceding task turns."
        ),
    )

    # Do not imply that an absence of detected dissatisfaction
    # constitutes evidence of satisfaction.
    if dsat_score is None:

        st.caption("DSAT observation unavailable.")

    elif dsat.get("dsat_pred"):

        st.caption("Expressed dissatisfaction detected.")

    else:

        st.caption("No expressed dissatisfaction detected.")

    if dsat.get("dsat_uncertain"):

        st.caption(
            "Advisory: score is near the detection threshold."
        )

    st.caption(
        "Restricted feedback signal; not a measure "
        "of actual user satisfaction."
    )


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