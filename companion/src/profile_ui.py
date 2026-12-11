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

from .public_access import log_current_exception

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

        log_current_exception()

        st.warning(
            "Historical references are currently unavailable."
        )

        return None


# ============================================================
# 3. SHARED CHART HELPERS
# ============================================================

def _style_chart(chart, height):
    """
    Apply compact and consistent chart typography.

    Retain Streamlit's active light/dark theme and use
    a browser-safe sans-serif fallback when the branded
    Lato font is not locally available.
    """

    return (
        chart
        .properties(height=height)
        .configure_view(
            stroke=None,
        )
        .configure_axis(
            labelFont="sans-serif",
            titleFont="sans-serif",
            labelFontSize=11,
            titleFontSize=11,
            labelPadding=5,
            titlePadding=8,
            domain=False,
            ticks=False,
        )
        .configure_legend(
            labelFont="sans-serif",
            titleFont="sans-serif",
            labelFontSize=11,
            titleFontSize=11,
            labelLimit=150,
        )
        .configure_title(
            font="sans-serif",
            fontSize=13,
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

def render_profile(
    state: dict,
    display_names: dict,
    qa_enabled: bool = False,
):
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

    # Expose alternative historical populations only
    # in Developer / QA Mode.
    if qa_enabled:

        population = _select_reference(
            "profile_reference_population"
        )

    else:

        population = PRIMARY_REFERENCE

        st.caption(
            "Compared with Lower Aggravation conversations"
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
            axis=alt.Axis(
                labelOverlap=False,
                labelFontSize=11,
            ),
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

    # Expose detailed benchmark coverage in Developer Mode only.
    if qa_enabled:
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
# ADAPTIVE TRAJECTORY MARKERS
# ============================================================

def _adaptive_marker_layer(
    chart,
    maximum_position: int,
    value_field: str,
    groupby: list,
):
    """
    Reduce visual marker density as conversations grow.

    Apply filtering exclusively to the point-marker layer.
    Preserve every observation in the underlying line chart.

    Retain the first and last valid observations of each
    series segment, including isolated observations.

    This is a presentation operation, not analytical sampling.
    """
    if maximum_position <= 25:
        return chart
    elif maximum_position <= 50:
        interval = 2
    elif maximum_position <= 100:
        interval = 5
    elif maximum_position <= 250:
        interval = 10
    else:
        interval = (maximum_position + 24) // 25

    # Identify valid segment endpoints without modifying
    # the underlying analytical DataFrame.
    return (
        chart
        .transform_filter(f"isValid(datum.{value_field})")
        .transform_joinaggregate(
            marker_first="min(position)",
            marker_last="max(position)",
            groupby=groupby,
        )
        .transform_filter(
            f"(datum.position - 1) % {interval} === 0 || "
            "datum.position === datum.marker_first || "
            "datum.position === datum.marker_last"
        )
    )
# ============================================================
# 6. STEERING TRAJECTORY
# ============================================================
def _render_employed_trajectory(
    state: dict,
    display_names: dict,
    task_turns: list,
):
    """
    Render the cumulative densities of all employed tactics.

    HIGH-LEVEL OVERVIEW
    -------------------
    Provide an interactive longitudinal view of steering
    behavior without requiring historical population or
    individual tactic dropdowns.

    Native Streamlit selection pills allow users to highlight
    one or more trajectories while muting the remaining lines.

    DATA FLOW
    ---------
    Stored steering predictions
        -> task-relative cumulative snapshots
        -> identify tactics employed at least once
        -> construct tactic-specific trajectories
        -> capture user highlighting selections
        -> render a combined semantic-color chart.

    INTERACTION
    -----------
    - No selection: display all trajectories normally.
    - Select a tactic: highlight its trajectory.
    - Select multiple tactics: highlight those trajectories.
    - Deselect all tactics: restore the original chart.

    INVARIANTS
    ----------
    - Never exclude a tactic that has actually been detected.
    - Never convert missing measurements into zero.
    - Preserve original task-relative positions.
    - Use available classifications as the density denominator.
    - Preserve the established semantic color palette.
    - Perform no new model inference.
    - Avoid browser-side Altair selection parameters.
    """

    # ========================================================
    # 1. RETRIEVE CUMULATIVE STEERING MEASUREMENTS
    # ========================================================

    trajectory = trajectory_for_turn(
        state,
        task_turns[-1]["turn_id"],
    )

    latest = trajectory[-1]

    # A tactic is active if it has occurred at least once
    # anywhere within the current analytical task.

    active_labels = [
        label
        for label in STEERING_LABELS
        if latest["tactics"][label]["count"] > 0
    ]

    if not active_labels:

        if latest["n_available_turns"] == 0:

            st.caption(
                "Steering classifications are unavailable."
            )

        else:

            st.caption(
                "No steering tactics detected yet."
            )

        return

    # ========================================================
    # 2. BUILD LONG-FORM TRAJECTORY DATA
    # ========================================================

    frames = []

    for label in active_labels:

        rows = []

        for snapshot in trajectory:

            rows.append({

                "position":
                    snapshot["position"],

                "tactic":
                    TACTIC_CODES[label],

                "display_name":
                    display_names.get(label, label),

                "observed":
                    snapshot["tactics"][label]["density"],

                "count":
                    snapshot["tactics"][label]["count"],

                "available_predictions":
                    snapshot["n_available_turns"],

                "prediction_available":
                    snapshot["prediction_available"],
            })

        # Assign missing-data segments independently for
        # each tactic. Preserve genuine gaps in available
        # cumulative density measurements.

        frames.append(
            _with_segments(
                pd.DataFrame(rows),
                "observed",
            )
        )

    frame = pd.concat(
        frames,
        ignore_index=True,
    )

    # Restrict the legend and highlighting controls to
    # tactics actually employed during the current task.

    active_codes = [
        TACTIC_CODES[label]
        for label in active_labels
    ]

    active_colors = [
        STEERING_COLORS[label]
        for label in active_labels
    ]

    # ========================================================
    # 3. NATIVE TACTIC HIGHLIGHTING CONTROLS
    # ========================================================

    # Streamlit manages the selection state independently
    # of the Altair chart.
    #
    # This avoids the browser-side Vega-Lite selection
    # parameters that caused the previous rendering issue.
    #
    # Scope the selection to the active analytical task
    # so a new task starts with an independent selection.

    selected_codes = st.pills(
        "Highlight steering tactics",
        options=active_codes,
        selection_mode="multi",
        default=[],
        key=f"trajectory_highlight_{state['task_id']}",
        label_visibility="collapsed",
    )

    # An empty selection means all trajectories are visible
    # at normal intensity rather than all being muted.

    highlighted_codes = (
        selected_codes
        if selected_codes
        else active_codes
    )

    # Calculate visual opacity directly in Python.
    #
    # These columns affect presentation only. They do not
    # modify the underlying cumulative steering measurements.

    frame["highlighted"] = frame["tactic"].isin(
        highlighted_codes
    )

    frame["outline_opacity"] = frame["highlighted"].map({
        True: 0.35,
        False: 0.03,
    })

    frame["line_opacity"] = frame["highlighted"].map({
        True: 1.0,
        False: 0.12,
    })

    frame["point_opacity"] = frame["highlighted"].map({
        True: 1.0,
        False: 0.08,
    })

    # ========================================================
    # 4. DEFINE SHARED CHART COORDINATES
    # ========================================================

    base = alt.Chart(frame).encode(

        x=_turn_axis(latest["position"]),

        y=_density_axis(
            "observed:Q",
            "Cumulative density",
        ),

        detail=[
            alt.Detail("tactic:N"),
            alt.Detail("segment:N"),
        ],

        order=alt.Order("position:Q"),

        tooltip=[

            alt.Tooltip(
                "display_name:N",
                title="Tactic",
            ),

            alt.Tooltip(
                "position:Q",
                title="Task turn",
                format="d",
            ),

            alt.Tooltip(
                "observed:Q",
                title="Cumulative density",
                format=".1%",
            ),

            alt.Tooltip(
                "count:Q",
                title="Occurrences",
                format="d",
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

    # Preserve the original semantic colors regardless
    # of which trajectories are currently highlighted.

    color_encoding = alt.Color(

        "tactic:N",

        title=None,

        scale=alt.Scale(
            domain=active_codes,
            range=active_colors,
        ),

        legend=alt.Legend(
            orient="top",
            columns=4,
            symbolType="stroke",
        ),
    )

    # ========================================================
    # 5. NEUTRAL LINE OUTLINES
    # ========================================================

    # Neutral outlines preserve visibility of darker
    # taxonomy colors, particularly navy CTM.
    #
    # Opacity is supplied directly by the prepared data.
    # No interactive Altair parameters are necessary.

    outline = base.mark_line(
        color=REFERENCE_COLOR,
        strokeWidth=4,
    ).encode(

        opacity=alt.Opacity(
            "outline_opacity:Q",
            scale=None,
            legend=None,
        ),
    )

    # ========================================================
    # 6. SEMANTICALLY COLORED TRAJECTORIES
    # ========================================================

    # Selected tactics retain their full semantic color.
    # Nonselected tactics remain visible as faint references.

    lines = base.mark_line(
        strokeWidth=2.5,
    ).encode(

        color=color_encoding,

        opacity=alt.Opacity(
            "line_opacity:Q",
            scale=None,
            legend=None,
        ),
    )

    # ========================================================
    # 7. MATCHING POINT MARKERS
    # ========================================================

    # Apply corresponding opacity to point markers so
    # muted trajectories do not retain prominent points.

    points = base.mark_point(
        filled=True,
        size=45,
        stroke=REFERENCE_COLOR,
        strokeWidth=0.7,
    ).encode(
        color=color_encoding,
        opacity=alt.Opacity(
            "point_opacity:Q",
            scale=None,
            legend=None,
        ),
    )
    # Reduce marker overcrowding while preserving the complete
    # trajectory, semantic colors and tactic highlighting.
    points = _adaptive_marker_layer(
        points,
        maximum_position=latest["position"],
        value_field="observed",
        groupby=["tactic", "segment"],
    )
    # ========================================================
    # 8. RENDER THE COMBINED TRAJECTORY
    # ========================================================

    # Retain the original three-layer chart architecture.
    # Reduce chart height slightly to accommodate the
    # native highlighting controls.

    chart = (
        outline + lines + points
    ).resolve_scale(
        opacity="independent",
    )

    _show_chart(
        chart,
        250,
    )

    st.caption(
        "Select tactics to highlight. "
        "Deselect all to restore every line."
    )

    # ========================================================
    # 9. MEASUREMENT COVERAGE
    # ========================================================

    # Missing current classifications do not invalidate
    # previously accumulated available measurements.

    if latest["n_unavailable_turns"] > 0:

        st.caption(
            f"{latest['n_available_turns']}/"
            f"{latest['n_observed_turns']} "
            "predictions available."
        )
def render_trajectory(
    state: dict,
    display_names: dict,
    qa_enabled: bool = False,
):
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

    # Ordinary users receive the combined trajectory
    # without additional analytical configuration.

    if not qa_enabled:
        _render_employed_trajectory(
            state,
            display_names,
            task_turns,
        )

        return

    # Developer / QA Mode additionally supports focused
    # historical comparisons for individual tactics.

    label = st.selectbox(
        "Steering tactic",
        options=[
            "all_employed",
            *STEERING_LABELS,
        ],
        format_func=lambda item: (
            "All employed tactics"
            if item == "all_employed"
            else (
                f"{TACTIC_CODES[item]} · "
                f"{display_names.get(item, item)}"
            )
        ),
        index=0,
        key="trajectory_tactic",
    )

    if label == "all_employed":
        _render_employed_trajectory(
            state,
            display_names,
            task_turns,
        )

        return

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
        y=_density_axis("observed:Q", "Cumulative density"),
        detail="segment:N",
        order=alt.Order("position:Q"),
        tooltip=[
            alt.Tooltip(
                "position:Q", title="Task turn", format="d"
            ),
            alt.Tooltip(
                "observed:Q", title="Observed density", format=".1%"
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

    # Preserve contrast for darker taxonomy colors.
    outline = observed_base.mark_line(
        color=REFERENCE_COLOR,
        strokeWidth=4.5,
        opacity=0.65,
    )

    # Preserve all observed measurements in the line.
    observed = observed_base.mark_line(
        color=color,
        strokeWidth=2.5,
    )

    # Render markers independently so their frequency can
    # adapt without removing observations from the line.
    observed_points = observed_base.mark_point(
        filled=True,
        color=color,
        stroke=REFERENCE_COLOR,
        strokeWidth=0.8,
        size=45,
    )

    observed_points = _adaptive_marker_layer(
        observed_points,
        maximum_position=maximum_position,
        value_field="observed",
        groupby=["segment"],
    )

    _show_chart(
        ranges + historical + outline + observed + observed_points,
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
    Visualize stored DSAT and Aggravation measurements.

    DATA FLOW
    ---------
    Captured outcome measurements
        -> task-relative observation series
        -> independent missing-data segments
        -> complete line trajectories
        -> adaptive point-marker layers.

    INVARIANTS
    ----------
    - No new detector inference.
    - No recalculation of Aggravation.
    - No interpolation across missing observations.
    - Preserve semantic colors and original task positions.
    - Reduce visual markers, not analytical observations.
    """
    render_outcome_overview(state)

    task_turns = current_task_turns(state)

    if not task_turns:
        return

    # Retrieve the original captured outcome measurements.
    rows = []

    for turn in task_turns:
        dsat = turn.get("dsat_analysis") or {}
        aggravation = turn.get("aggravation_analysis") or {}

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
    maximum_position = int(frame["position"].max())
    x = _turn_axis(maximum_position)

    # --------------------------------------------------------
    # 7.1 Construct independent outcome series
    # --------------------------------------------------------

    # Preserve missing-data boundaries independently for
    # DSAT and Aggravation.
    frames = []

    for field in ("DSAT", "Aggravation"):
        series = frame[["position", field]].copy()
        series = series.rename(columns={field: "score"})
        series["outcome"] = field

        frames.append(_with_segments(series, "score"))

    chart_frame = pd.concat(frames, ignore_index=True)

    # --------------------------------------------------------
    # 7.2 Shared coordinates and semantic colors
    # --------------------------------------------------------

    base = alt.Chart(chart_frame).encode(
        x=x,
        y=alt.Y(
            "score:Q",
            title="Score",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".2f"),
        ),
        color=alt.Color(
            "outcome:N",
            title=None,
            scale=alt.Scale(
                domain=["DSAT", "Aggravation"],
                range=[DSAT_COLOR, AGGRAVATION_COLOR],
            ),
            legend=alt.Legend(
                orient="top",
                direction="horizontal",
                symbolType="stroke",
            ),
        ),
        detail=[
            alt.Detail("outcome:N"),
            alt.Detail("segment:N"),
        ],
        order=alt.Order("position:Q"),
        tooltip=[
            alt.Tooltip(
                "outcome:N", title="Measurement"
            ),
            alt.Tooltip(
                "position:Q", title="Task turn", format="d"
            ),
            alt.Tooltip(
                "score:Q", title="Score", format=".3f"
            ),
        ],
    )

    # --------------------------------------------------------
    # 7.3 Complete lines and adaptive markers
    # --------------------------------------------------------

    # Retain every valid measurement in the line trajectories.
    lines = base.mark_line(strokeWidth=2.5)

    # Reduce only the number of visible point markers.
    points = base.mark_point(
        filled=True,
        size=40,
    )

    points = _adaptive_marker_layer(
        points,
        maximum_position=maximum_position,
        value_field="score",
        groupby=["outcome", "segment"],
    )

    _show_chart(lines + points, 220)

    st.caption(
        "Aggravation: trailing two-turn mean of "
        "available DSAT scores."
    )

# ============================================================
# 8. HISTORICAL PREFIX QA DIAGNOSTICS
# ============================================================

def render_profile_qa(state: dict, turn: dict):
    """
    Inspect cumulative steering measurements and exact historical
    references through a selected conversation turn.

    Reconstruct deterministic profiles from stored classifications
    without executing new model inference.

    Use the default Lower Aggravation reference population.
    Preserve unavailable benchmark statistics as missing values,
    including positions beyond the published reference coverage.
    """
    with st.expander("Steering profile and historical benchmarks"):
        profile = profile_for_turn(state, turn["turn_id"])

        # Display observation coverage and research provenance.
        st.json({
            "position": profile["position"],
            "observed_turns": profile["n_observed_turns"],
            "available_predictions": profile["n_available_turns"],
            "unavailable_predictions": profile["n_unavailable_turns"],
            "uncertain_no_steering": profile["n_uncertain_no_steering"],
            "coverage": round(profile["coverage"], 3),
            "benchmark_version": BENCHMARK_VERSION,
            "reference_population": PRIMARY_REFERENCE,
        })

        # Observed steering measurements remain available
        # independently of historical benchmark availability.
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

        # Retrieve exact-position historical comparisons.
        service = _available_benchmark_service()

        if service is None:
            st.caption("Historical benchmark service unavailable.")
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

        # Reindex instead of using strict column selection.
        # Unavailable historical fields remain missing rather
        # than raising a KeyError or being replaced with zero.
        frame = pd.DataFrame(comparison).reindex(columns=columns)

        st.dataframe(
            frame.round(3),
            hide_index=True,
            width="stretch",
        )

        # Distinguish unavailable historical positions from
        # valid observed steering measurements.
        if frame.empty or frame["status"].eq("not_found").all():
            st.info(
                f"No historical benchmark reference is available "
                f"for task turn {profile['position']}. "
                "Observed steering measurements remain available."
            )
        elif not frame["status"].eq("eligible").any():
            st.caption(
                "No eligible historical references are available "
                "for this task position."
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