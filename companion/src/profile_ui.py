"""
Interactive steering profiles and longitudinal visualizations.

HIGH-LEVEL OVERVIEW
-------------------
Present the live steering measurements and frozen historical
reference statistics in a compact, navigable analytical workspace.

This module connects three existing analytical sources:

    steering_profile.py
        Task-relative cumulative steering measurements.

    benchmark_service.py
        Verified position-matched historical references.

    dsat_service.py / aggravation.py
        Captured conversational outcome measurements.

DATA FLOW
---------
Stored conversation state
        |
        +--> Cumulative steering measurements
        |             |
        |             +--> Historical benchmark lookup
        |                         |
        |                         v
        |              Profile and trajectory charts
        |
        +--> Stored DSAT and Aggravation measurements
                                  |
                                  v
                       Outcome trajectory chart

DESIGN AND SCIENTIFIC INVARIANTS
--------------------------------
- No model inference or hosted LLM requests during rendering.
- No substitution of unsupported historical references.
- Missing measurements are not converted to zero.
- Historical percentiles are not confidence intervals.
- All measurements respect analytical task boundaries.
- Semantic colors originate from project_branding.py.
- Charts resize to the available Companion workspace.
- Detailed analytical views remain independently accessible.
"""

import traceback

import altair as alt
import pandas as pd
import streamlit as st

from project_branding import (
    BRAND_COLORS,
    STEERING_COLORS,
    DEFAULT_FONT,
)

from .benchmark_service import (
    BenchmarkService,
    PRIMARY_REFERENCE,
    REFERENCE_POPULATIONS,
    TACTIC_CODES,
    BENCHMARK_VERSION,
)

from .conversation_state import current_task_turns

from .steering_profile import (
    STEERING_LABELS,
    profile_for_turn,
    trajectory_for_turn,
)

from .outcome_ui import render_outcome_overview

from .ui_theme import (
    DSAT_COLOR,
    AGGRAVATION_COLOR,
    REFERENCE_COLOR,
)


# ============================================================
# 1. SHARED VISUALIZATION CONFIGURATION
# ============================================================

# Fixed chart heights preserve the existing 550-pixel
# Companion workspace. Width adjusts to the available panel.

PROFILE_CHART_HEIGHT = 210

TRAJECTORY_CHART_HEIGHT = 210

TACTIC_ORDER = [
    TACTIC_CODES[label]
    for label in STEERING_LABELS
]

TACTIC_PALETTE = [
    STEERING_COLORS[label]
    for label in STEERING_LABELS
]


# ============================================================
# 2. CACHED HISTORICAL BENCHMARK RESOURCE
# ============================================================

@st.cache_resource(show_spinner=False)
def get_benchmark_service():
    """
    Load and verify the immutable historical reference library.

    The resource is shared across application sessions.
    User-specific profile measurements are never cached here.
    """

    return BenchmarkService()


def _available_benchmark_service():
    """
    Recover gracefully from unavailable historical assets.

    Live steering measurements remain usable even if the
    historical reference library cannot be loaded.
    """

    try:

        return get_benchmark_service()

    except Exception:

        traceback.print_exc()

        st.warning(
            "Historical references are currently unavailable."
        )

        return None


# ============================================================
# 3. SHARED CHART HELPERS
# ============================================================

def _style_chart(chart, height):
    """
    Apply compact, application-specific chart styling.

    Preserve Streamlit's active light or dark theme rather
    than applying the notebook theme's fixed white background.

    Semantic data colors are assigned explicitly by each chart.
    """

    return (
        chart
        .properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            labelFont=DEFAULT_FONT,
            titleFont=DEFAULT_FONT,
            labelFontSize=11,
            titleFontSize=11,
            labelPadding=5,
            titlePadding=8,
            domain=False,
            ticks=False,
        )
        .configure_legend(
            labelFont=DEFAULT_FONT,
            titleFont=DEFAULT_FONT,
            labelFontSize=11,
        )
    )


def _show_chart(chart, height):
    """Render a compact responsive Altair visualization."""

    st.altair_chart(
        _style_chart(chart, height),
        width="stretch",
        theme="streamlit",
    )


def _turn_axis(max_position):
    """
    Construct a shared integer-valued task-position axis.

    Preserve positions even when some measurements are
    unavailable. Missing turns must not disappear from time.
    """

    return alt.X(
        "position:Q",
        title="Task turn",
        scale=alt.Scale(
            domain=[1, max(2, max_position)],
            nice=False,
        ),
        axis=alt.Axis(
            format="d",
            tickMinStep=1,
            grid=False,
        ),
    )


def _density_axis(field, title=None):
    """Use a common 0–100% density scale."""

    return alt.Y(
        field,
        title=title,
        scale=alt.Scale(domain=[0, 1]),
        axis=alt.Axis(format=".0%"),
    )


def _with_segments(frame, field):
    """
    Assign a new line segment after every missing observation.

    This prevents a trajectory from visually connecting
    nonadjacent available observations across missing turns.

    The original task positions remain unchanged.
    """

    result = frame.copy()

    result["segment"] = (
        result[field]
        .isna()
        .cumsum()
        .astype(int)
    )

    return result


# ============================================================
# 4. REFERENCE POPULATION SELECTION
# ============================================================

def _select_reference(key):
    """
    Offer the three published historical reference populations.

    Lower Aggravation remains the default comparison.
    Selecting a population never modifies the underlying data.
    """

    return st.selectbox(
        "Historical reference",
        options=REFERENCE_POPULATIONS,
        index=REFERENCE_POPULATIONS.index(
            PRIMARY_REFERENCE
        ),
        key=key,
        help=(
            "Historical populations are defined by completed-task "
            "Aggravation. Comparisons are descriptive, not optimal "
            "steering targets."
        ),
    )


# ============================================================
# 5. CUMULATIVE STEERING PROFILE
# ============================================================

def render_profile(state: dict, display_names: dict):
    """
    Compare the current task's cumulative steering profile
    with historical references at the identical turn position.

    The chart contains:
        - Observed density for each tactic.
        - Eligible historical mean.
        - Empirical 25th–75th percentile interval.

    Unavailable historical statistics are omitted without
    removing the corresponding live steering measurement.
    """

    st.markdown("**Cumulative Steering Profile**")

    task_turns = current_task_turns(state)

    if not task_turns:

        st.caption(
            "Submit a prompt to begin building a steering profile."
        )

        return

    latest = task_turns[-1]

    profile = profile_for_turn(
        state,
        latest["turn_id"],
    )

    st.caption(
        f"Task {state['task_number']} · "
        f"Turn {profile['position']} · "
        f"{profile['n_available_turns']}/"
        f"{profile['n_observed_turns']} predictions available"
    )

    population = _select_reference(
        "profile_reference_population"
    )

    service = _available_benchmark_service()

    # --------------------------------------------------------
    # 5.1 Assemble comparison data
    # --------------------------------------------------------

    if service is not None:

        rows = service.compare_profile(
            profile,
            population,
        )

    else:

        # Retain observed measurements if historical
        # reference retrieval fails.
        rows = [
            {
                "label": label,
                "tactic": TACTIC_CODES[label],
                "observed_density":
                    profile["tactics"][label]["density"],
                "observed_count":
                    profile["tactics"][label]["count"],
                "mean_density": None,
                "density_p25": None,
                "density_p75": None,
                "parent_conversations": None,
                "reference_eligible": False,
                "status": "unavailable",
            }
            for label in STEERING_LABELS
        ]

    for row in rows:

        row["display_name"] = display_names.get(
            row["label"],
            row["label"],
        )

    frame = pd.DataFrame(rows)

    # --------------------------------------------------------
    # 5.2 Define the chart's shared coordinates
    # --------------------------------------------------------

    base = alt.Chart(frame).encode(

        y=alt.Y(
            "tactic:N",
            title=None,
            sort=TACTIC_ORDER,
        ),

    )

    density_scale = alt.Scale(domain=[0, 1])

    # --------------------------------------------------------
    # 5.3 Empirical historical variation
    # --------------------------------------------------------

    # The percentile range describes historical variation,
    # not uncertainty around the estimated historical mean.

    interval = (
        base
        .transform_filter(
            alt.datum.reference_eligible == True
        )
        .mark_rule(
            color=REFERENCE_COLOR,
            strokeWidth=14,
            opacity=0.25,
        )
        .encode(

            x=alt.X(
                "density_p25:Q",
                scale=density_scale,
                title="Cumulative density",
                axis=alt.Axis(format=".0%"),
            ),

            x2=alt.X2("density_p75:Q"),
        )
    )

    # --------------------------------------------------------
    # 5.4 Observed live density
    # --------------------------------------------------------

    observed = (
        base
        .mark_bar(
            size=7,
            cornerRadiusEnd=2,
            stroke=REFERENCE_COLOR,
            strokeWidth=0.4,
        )
        .encode(

            x=alt.X(
                "observed_density:Q",
                title="Cumulative density",
                scale=density_scale,
                axis=alt.Axis(format=".0%"),
            ),

            color=alt.Color(
                "tactic:N",
                scale=alt.Scale(
                    domain=TACTIC_ORDER,
                    range=TACTIC_PALETTE,
                ),
                legend=None,
            ),

            tooltip=[
                alt.Tooltip(
                    "display_name:N",
                    title="Tactic",
                ),
                alt.Tooltip(
                    "observed_count:Q",
                    title="Occurrences",
                    format="d",
                ),
                alt.Tooltip(
                    "observed_density:Q",
                    title="Observed density",
                    format=".1%",
                ),
            ],
        )
    )

    # --------------------------------------------------------
    # 5.5 Historical mean marker
    # --------------------------------------------------------

    historical_mean = (
        base
        .transform_filter(
            alt.datum.reference_eligible == True
        )
        .mark_tick(
            color=REFERENCE_COLOR,
            thickness=2.5,
            size=20,
        )
        .encode(

            x=alt.X(
                "mean_density:Q",
                scale=density_scale,
            ),

            tooltip=[
                alt.Tooltip(
                    "display_name:N",
                    title="Tactic",
                ),
                alt.Tooltip(
                    "mean_density:Q",
                    title="Historical mean",
                    format=".1%",
                ),
                alt.Tooltip(
                    "density_p25:Q",
                    title="25th percentile",
                    format=".1%",
                ),
                alt.Tooltip(
                    "density_p75:Q",
                    title="75th percentile",
                    format=".1%",
                ),
                alt.Tooltip(
                    "parent_conversations:Q",
                    title="Parent conversations",
                    format=",d",
                ),
            ],
        )
    )

    _show_chart(
        interval + observed + historical_mean,
        PROFILE_CHART_HEIGHT,
    )

    st.caption(
        "Colored bar: observed density · Marker: historical mean "
        "· Shading: historical interquartile range."
    )

    # --------------------------------------------------------
    # 5.6 Coverage and interpretation safeguards
    # --------------------------------------------------------

    n_eligible = int(
        frame["reference_eligible"].sum()
    )

    st.caption(
        f"Eligible historical references: "
        f"{n_eligible}/{len(STEERING_LABELS)}"
    )

    if profile["n_available_turns"] == 0:

        st.caption(
            "Observed steering densities are unavailable."
        )

    if n_eligible < len(STEERING_LABELS):

        st.caption(
            "Unsupported references are omitted; "
            "no other turn position is substituted."
        )

    st.caption(
        "Historical ranges describe variation, "
        "not optimal steering targets."
    )


# ============================================================
# 6. STEERING TRAJECTORY
# ============================================================

def render_trajectory(state: dict, display_names: dict):
    """
    Display one selected tactic's cumulative density across
    the current task, with position-matched historical context.

    The observed density uses all available predictions
    through each position. Every historical reference is
    matched independently to that exact position.
    """

    st.markdown("**Steering Trajectory**")

    task_turns = current_task_turns(state)

    if not task_turns:

        st.caption(
            "Submit a prompt to begin building a trajectory."
        )

        return

    label = st.selectbox(
        "Steering tactic",
        options=STEERING_LABELS,
        format_func=lambda item: (
            f"{TACTIC_CODES[item]} · "
            f"{display_names.get(item, item)}"
        ),
        index=2,
        key="trajectory_tactic",
    )

    population = _select_reference(
        "trajectory_reference_population"
    )

    trajectory = trajectory_for_turn(
        state,
        task_turns[-1]["turn_id"],
    )

    service = _available_benchmark_service()

    rows = []

    for snapshot in trajectory:

        position = snapshot["position"]

        reference = (
            service.lookup(
                position,
                label,
                population,
            )
            if service is not None
            else {}
        )

        rows.append({

            "position": position,

            "observed":
                snapshot["tactics"][label]["density"],

            "reference":
                reference.get("mean_density"),

            "p25":
                reference.get("density_p25"),

            "p75":
                reference.get("density_p75"),

            "available_predictions":
                snapshot["n_available_turns"],

            "prediction_available":
                snapshot["prediction_available"],

            "reference_status":
                reference.get("status", "unavailable"),
        })

    frame = pd.DataFrame(rows)

    maximum_position = trajectory[-1]["position"]

    x = _turn_axis(maximum_position)

    color = STEERING_COLORS[label]

    # --------------------------------------------------------
    # 6.1 Historical empirical ranges
    # --------------------------------------------------------

    # A position-specific range avoids implying an estimated
    # distribution between discrete task-turn positions.

    ranges = (
        alt.Chart(frame)
        .mark_rule(
            color=REFERENCE_COLOR,
            strokeWidth=7,
            opacity=0.25,
        )
        .encode(
            x=x,
            y=_density_axis("p25:Q"),
            y2=alt.Y2("p75:Q"),
        )
    )

    # --------------------------------------------------------
    # 6.2 Historical mean trajectory
    # --------------------------------------------------------

    historical = (
        alt.Chart(
            _with_segments(frame, "reference")
        )
        .mark_line(
            color=REFERENCE_COLOR,
            strokeDash=[5, 4],
            strokeWidth=2,
            point=True,
        )
        .encode(

            x=x,

            y=_density_axis(
                "reference:Q",
                "Cumulative density",
            ),

            detail="segment:N",

            tooltip=[
                alt.Tooltip(
                    "position:Q",
                    title="Task turn",
                    format="d",
                ),
                alt.Tooltip(
                    "reference:Q",
                    title="Historical mean",
                    format=".1%",
                ),
                alt.Tooltip(
                    "p25:Q",
                    title="25th percentile",
                    format=".1%",
                ),
                alt.Tooltip(
                    "p75:Q",
                    title="75th percentile",
                    format=".1%",
                ),
            ],
        )
    )

    # --------------------------------------------------------
    # 6.3 Observed trajectory
    # --------------------------------------------------------

    observed_base = alt.Chart(
        _with_segments(frame, "observed")
    ).encode(

        x=x,

        y=_density_axis(
            "observed:Q",
            "Cumulative density",
        ),

        detail="segment:N",

        tooltip=[
            alt.Tooltip(
                "position:Q",
                title="Task turn",
                format="d",
            ),
            alt.Tooltip(
                "observed:Q",
                title="Observed density",
                format=".1%",
            ),
            alt.Tooltip(
                "available_predictions:Q",
                title="Available predictions",
                format="d",
            ),
            alt.Tooltip(
                "prediction_available:N",
                title="Current prediction available",
            ),
        ],
    )

    # Neutral outline preserves contrast for the darker
    # taxonomy colors without changing their semantic identity.

    outline = observed_base.mark_line(
        color=REFERENCE_COLOR,
        strokeWidth=4.5,
        opacity=0.65,
    )

    observed = observed_base.mark_line(
        color=color,
        strokeWidth=2.5,
        point={
            "filled": True,
            "fill": color,
            "stroke": REFERENCE_COLOR,
            "strokeWidth": 0.8,
            "size": 45,
        },
    )

    _show_chart(
        ranges + historical + outline + observed,
        TRAJECTORY_CHART_HEIGHT,
    )

    st.caption(
        "Solid: observed density · Dashed: historical mean "
        "· Shaded intervals: historical interquartile range."
    )

    eligible = int(frame["reference"].notna().sum())

    st.caption(
        f"Historical reference available at "
        f"{eligible}/{len(frame)} task positions."
    )

    if not frame["prediction_available"].all():

        st.caption(
            "Observed density uses available predictions only. "
            "A missing current prediction does not erase the "
            "previously accumulated measurements."
        )


# ============================================================
# 7. CONVERSATIONAL OUTCOME TRAJECTORY
# ============================================================

def render_outcome_trajectory(state: dict):
    """
    Visualize the actual stored DSAT and Aggravation values.

    Do not run the detector again or reconstruct Aggravation
    from independently calculated display values.
    """

    render_outcome_overview(state)

    task_turns = current_task_turns(state)

    if not task_turns:

        return

    rows = []

    for turn in task_turns:

        dsat = turn.get("dsat_analysis") or {}

        aggravation = (
            turn.get("aggravation_analysis") or {}
        )

        rows.append({

            "position": turn["task_position"],

            "DSAT": (
                dsat.get("dsat_score")
                if dsat.get("inference_status") == "ok"
                else None
            ),

            "Aggravation": (
                aggravation.get("aggravation")
                if aggravation.get("aggravation_valid")
                else None
            ),
        })

    frame = pd.DataFrame(rows)

    x = _turn_axis(
        int(frame["position"].max())
    )

    layers = []

    # Use separate series with independently assigned
    # missing-data segments. Missing DSAT does not necessarily
    # imply missing Aggravation.

    for field, color in (
        ("DSAT", DSAT_COLOR),
        ("Aggravation", AGGRAVATION_COLOR),
    ):

        layer = (
            alt.Chart(
                _with_segments(frame, field)
            )
            .mark_line(
                color=color,
                strokeWidth=2.5,
                point=True,
            )
            .encode(

                x=x,

                y=alt.Y(
                    f"{field}:Q",
                    title="Detector-derived score",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".2f"),
                ),

                detail="segment:N",

                tooltip=[
                    alt.Tooltip(
                        "position:Q",
                        title="Task turn",
                        format="d",
                    ),
                    alt.Tooltip(
                        f"{field}:Q",
                        title=field,
                        format=".3f",
                    ),
                ],
            )
        )

        layers.append(layer)

    _show_chart(
        alt.layer(*layers),
        155,
    )

    st.markdown(
        f":red[DSAT] — coral · "
        f":blue[Aggravation] — blue"
    )

    st.caption(
        "Aggravation is the mean of available DSAT scores "
        "across the current and immediately preceding turns."
    )


# ============================================================
# 8. HISTORICAL PREFIX QA DIAGNOSTICS
# ============================================================

def render_profile_qa(state: dict, turn: dict):
    """
    Inspect the cumulative measurements and exact historical
    references through a selected conversation turn.

    Deterministic profile calculations are reconstructed from
    stored classifications. No new model inference occurs.

    The reference lookup uses the default Lower Aggravation
    population to make QA comparisons reproducible.
    """

    with st.expander("Steering profile and historical benchmarks"):

        profile = profile_for_turn(
            state,
            turn["turn_id"],
        )

        st.json({

            "position":
                profile["position"],

            "observed_turns":
                profile["n_observed_turns"],

            "available_predictions":
                profile["n_available_turns"],

            "unavailable_predictions":
                profile["n_unavailable_turns"],

            "uncertain_no_steering":
                profile["n_uncertain_no_steering"],

            "coverage":
                round(profile["coverage"], 3),

            "benchmark_version":
                BENCHMARK_VERSION,

            "reference_population":
                PRIMARY_REFERENCE,
        })

        measurements = []

        for label, values in profile["tactics"].items():

            measurements.append({

                "Tactic": TACTIC_CODES[label],

                "Count": values["count"],

                "Density": (
                    round(values["density"], 3)
                    if values["density"] is not None
                    else None
                ),

                "Repeated": values["repeated"],

                "Max run": values["max_run"],
            })

        st.dataframe(
            pd.DataFrame(measurements),
            hide_index=True,
            width="stretch",
        )

        service = _available_benchmark_service()

        if service is None:

            return

        comparison = service.compare_profile(
            profile,
            PRIMARY_REFERENCE,
        )

        columns = [
            "tactic",
            "observed_density",
            "mean_density",
            "density_difference",
            "density_p25",
            "density_p75",
            "ci_lower_train",
            "ci_upper_train",
            "parent_conversations",
            "status",
        ]

        frame = pd.DataFrame(comparison)[columns]

        st.dataframe(
            frame.round(3),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Density difference is observed minus historical "
            "mean. It does not estimate intervention benefit."
        )

        st.caption(
            f"Verified benchmark library: "
            f"{service.n_references:,} references; "
            f"{service.n_eligible:,} eligible."
        )