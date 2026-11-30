"""Shared visualization branding for the Conversational Steering Capstone.

Project: Modeling Conversational Steering in Human–LLM Interaction
Status: experimental team standard (v0.1)

One palette and consistent chart defaults across Altair, Plotly, and
Matplotlib/Seaborn. No visualization library is required merely to import
this module; each library is imported only when its setup function is called.

Quick start
-----------
    from project_branding import enable_altair, sized
    enable_altair()

    from project_branding import enable_plotly
    enable_plotly()

    from project_branding import enable_matplotlib
    enable_matplotlib()

Semantic colors (DSAT/SAT, User/Assistant, dialogue states, eight steering
behaviors) should be applied explicitly with the dictionaries or scale
helpers below, rather than depending on arbitrary category ordering.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

BRAND_NAME = "Conversational Steering"
BRAND_VERSION = "0.1-experimental"
DEFAULT_WIDTH = 620
DEFAULT_HEIGHT = 340
DEFAULT_FONT = "Lato"  # Browser-side; CSS/browser may fall back if unavailable.
FALLBACK_FONT = "DejaVu Sans"  # Matplotlib-safe fallback if Lato isn't installed.

# 1. Core identity: navy + teal, with restrained neutral surfaces.
# These hex codes are the single source of truth for all charting libraries.
BRAND_COLORS = {
    "navy": "#17324F",          # Brand headings, high-emphasis text
    "teal": "#087E83",          # Main accent / primary data series
    "blue": "#3477B2",          # Secondary series / user messages
    "purple": "#7759B2",        # Assistant messages / distinct category
    "green": "#248069",         # SAT / proactive steering
    "amber": "#AA720D",         # Attention / middle-depth highlight
    "coral": "#C45A4D",         # DSAT / repair / reactive steering
    "mauve": "#995D8C",         # Additional categorical contrast
    "text": "#203145",          # Body/axes/title text
    "muted": "#64748B",         # Annotation / secondary text
    "grid": "#E4EAF0",          # Horizontal gridlines only
    "ice": "#F5F8FB",           # Highlight panels / light backgrounds
    "white": "#FFFFFF",         # Charts exported for docs, slides, and PDFs
    "neutral": "#9AA8B6",       # Missing, unknown, or no observed event
}

# Categorical palette: dark enough to remain legible against white.
# For >5 categories, also use clear legends, direct labels, or mark shapes.
BRAND_COLOR_SEQUENCE = [
    BRAND_COLORS["teal"],
    BRAND_COLORS["blue"],
    BRAND_COLORS["purple"],
    BRAND_COLORS["amber"],
    BRAND_COLORS["green"],
    BRAND_COLORS["coral"],
    BRAND_COLORS["mauve"],
    BRAND_COLORS["navy"],
]

# Diverging scale is ordered negative -> neutral -> positive.
BRAND_DIVERGING_SEQUENCE = [
    "#AC3F36", "#E6ADA5", BRAND_COLORS["white"], "#93CFC5", BRAND_COLORS["green"]
]

# 2. Meaningful mappings. Categories keep the same colors across figures.
# Names intentionally match the proposed eight-label human annotation taxonomy.
STEERING_COLORS = {
    "goal_specification": BRAND_COLORS["teal"],
    "context_provision": BRAND_COLORS["blue"],
    "requirements_constraints": BRAND_COLORS["purple"],
    "clarification_elaboration": BRAND_COLORS["mauve"],
    "correction_revision": BRAND_COLORS["coral"],
    "approach_exploration_brainstorming": BRAND_COLORS["amber"],
    "verification_challenge": BRAND_COLORS["green"],
    "collaborative_task_management": BRAND_COLORS["navy"],
}

ROLE_COLORS = {
    "user": BRAND_COLORS["blue"],
    "assistant": BRAND_COLORS["purple"],
}

STATE_COLORS = {
    "NEWTOPIC": BRAND_COLORS["teal"],
    "CONTINUATION": BRAND_COLORS["blue"],
    "REFINEMENT": BRAND_COLORS["purple"],
    "FEEDBACK": BRAND_COLORS["amber"],
}

OUTCOME_COLORS = {
    "DSAT": BRAND_COLORS["coral"],
    "SAT": BRAND_COLORS["green"],
    "No observed DSAT": BRAND_COLORS["neutral"],
    "Unknown": BRAND_COLORS["neutral"],
}

# Familiar names from the teammate's earlier project_branding.py.
BRAND_MAP_COLORS = {
    "primary": BRAND_COLORS["teal"],
    "secondary": BRAND_COLORS["coral"],
    "supporting": BRAND_COLORS["blue"],
    "background": BRAND_COLORS["ice"],
    "soft_highlight": "#EAF3F5",
}


def team_theme() -> dict[str, Any]:
    """
    Return the shared Vega-Lite / Altair visualization theme.

    Use a white chart background with dark, readable typography.
    Explicitly configure titles, subtitles, axes, legends,
    headers, and text marks to avoid inheriting low-contrast
    text colors from the notebook rendering environment.

    Semantic data colors remain independent of text styling.
    """

    return {
        "config": {

            # ------------------------------------------------
            # Chart background and general typography
            # ------------------------------------------------

            "background": BRAND_COLORS["white"],

            "view": {
                "fill": BRAND_COLORS["white"],
                "stroke": "transparent",
            },

            "font": DEFAULT_FONT,

            # ------------------------------------------------
            # Chart titles and subtitles
            # ------------------------------------------------

            # Use dark navy for titles and dark body text for
            # subtitles. Avoid muted colors for explanatory copy
            # that readers need to understand the visualization.
            "title": {
                "font": DEFAULT_FONT,
                "fontSize": 19,
                "fontWeight": 600,
                "color": BRAND_COLORS["navy"],

                "subtitleFont": DEFAULT_FONT,
                "subtitleFontSize": 13,
                "subtitleColor": BRAND_COLORS["text"],

                "anchor": "start",
                "offset": 16,
            },

            # ------------------------------------------------
            # Axis titles and tick labels
            # ------------------------------------------------

            # Explicitly set dark text colors rather than
            # relying on library or notebook defaults.
            "axis": {
                "labelFont": DEFAULT_FONT,
                "titleFont": DEFAULT_FONT,

                "labelFontSize": 13,
                "titleFontSize": 14,

                "labelColor": BRAND_COLORS["text"],
                "titleColor": BRAND_COLORS["navy"],

                "labelFontWeight": 500,
                "titleFontWeight": 600,

                "gridColor": BRAND_COLORS["grid"],
                "gridWidth": 1,

                "domain": False,
                "ticks": False,

                "labelPadding": 8,
                "titlePadding": 12,
            },

            "axisX": {
                "grid": False,
            },

            "axisY": {
                "grid": True,
            },

            # ------------------------------------------------
            # Legend titles and labels
            # ------------------------------------------------

            "legend": {
                "labelFont": DEFAULT_FONT,
                "titleFont": DEFAULT_FONT,

                "labelFontSize": 12,
                "titleFontSize": 13,

                "labelColor": BRAND_COLORS["text"],
                "titleColor": BRAND_COLORS["navy"],

                "labelFontWeight": 500,
                "titleFontWeight": 600,

                "orient": "bottom",
            },

            # ------------------------------------------------
            # Text marks and numerical annotations
            # ------------------------------------------------

            # This is particularly important for bar labels,
            # heatmap annotations, and other text drawn inside
            # the chart rather than on its axes.
            #
            # Individual charts may override this dark default
            # with white text when drawing over dark data marks.
            "text": {
                "font": DEFAULT_FONT,
                "fontSize": 13,
                "fontWeight": 500,
                "color": BRAND_COLORS["text"],
            },

            # ------------------------------------------------
            # Facet and repeated-chart headers
            # ------------------------------------------------

            # Maintain readable labels in multi-panel charts,
            # faceted distributions, and grouped visualizations.
            "header": {
                "labelFont": DEFAULT_FONT,
                "titleFont": DEFAULT_FONT,

                "labelFontSize": 13,
                "titleFontSize": 14,

                "labelColor": BRAND_COLORS["text"],
                "titleColor": BRAND_COLORS["navy"],

                "labelFontWeight": 600,
                "titleFontWeight": 600,
            },

            # ------------------------------------------------
            # Default data-mark styling
            # ------------------------------------------------

            "point": {
                "filled": True,
                "size": 65,
            },

            "line": {
                "strokeWidth": 2.5,
            },

            "bar": {
                "cornerRadiusEnd": 2,
            },

            # ------------------------------------------------
            # Shared categorical and diverging data palettes
            # ------------------------------------------------

            # Preserve the existing project color mappings.
            # These colors describe data rather than typography.
            "range": {
                "category": list(BRAND_COLOR_SEQUENCE),
                "diverging": list(BRAND_DIVERGING_SEQUENCE),
            },
        }
    }


def enable_altair(name: str = "conversational_steering") -> None:
    """Register and enable the shared Altair theme for this Python session.

    Supports Altair's `themes` registry and the newer `theme` spelling.
    In Altair 5/6 this can be called once at the top of each notebook.
    """
    import altair as alt

    # Altair >=5.5 uses the decorator-based `alt.theme` API;
    # Altair <=5.4 uses `alt.themes.register(name, function)`.
    # Prefer the current API to avoid deprecated `alt.themes` access.
    modern_theme = getattr(alt, "theme", None)
    if modern_theme is not None and hasattr(modern_theme, "register"):
        modern_theme.register(name, enable=True)(team_theme)
    else:
        alt.themes.register(name, team_theme)
        alt.themes.enable(name)


def enable() -> None:
    """Backwards-compatible alias for viz_theme.py's enable()."""
    enable_altair()


def sized(chart: Any, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> Any:
    """Apply shared figure dimensions to an Altair chart."""
    return chart.properties(width=width, height=height)


def altair_scale(color_map: dict[str, str]) -> Any:
    """Build an Altair scale with deterministic semantic category colors.

    Example:
        color=alt.Color('State:N', scale=altair_scale(STATE_COLORS))
    """
    import altair as alt
    return alt.Scale(domain=list(color_map), range=list(color_map.values()))


def steering_scale() -> Any:
    """Altair scale for the eight proposed steering labels."""
    return altair_scale(STEERING_COLORS)


def outcome_scale() -> Any:
    """Altair scale for DSAT, SAT, no observed DSAT, and unknown."""
    return altair_scale(OUTCOME_COLORS)


# Plotly: a dict template remains compatible with the earlier team script.
BRAND_PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": BRAND_COLORS["white"],
        "plot_bgcolor": BRAND_COLORS["white"],
        "font": {"family": "Lato, Arial, sans-serif", "size": 12, "color": BRAND_COLORS["text"]},
        "colorway": list(BRAND_COLOR_SEQUENCE),
        "title": {"font": {"family": "Lato, Arial, sans-serif", "size": 19, "color": BRAND_COLORS["navy"]},
                    "x": 0.0, "xanchor": "left"},
        "xaxis": {"showgrid": False, "zeroline": False, "showline": False},
        "yaxis": {"showgrid": True, "gridcolor": BRAND_COLORS["grid"],
                  "zeroline": False, "showline": False},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "orientation": "h",
                   "y": -0.2, "title": {"font": {"size": 12}}},
        "margin": {"l": 55, "r": 22, "t": 70, "b": 65},
        "hoverlabel": {"font": {"family": "Lato, Arial, sans-serif"}},
    }
}


def enable_plotly(name: str = "conversational_steering", set_default: bool = True) -> None:
    """Register the Plotly template; by default use it for new figures."""
    import plotly.io as pio
    import plotly.graph_objects as go

    pio.templates[name] = go.layout.Template(deepcopy(BRAND_PLOTLY_TEMPLATE))
    if set_default:
        pio.templates.default = name


def enable_matplotlib(use_seaborn: bool = False) -> str:
    """Apply shared Matplotlib (optionally Seaborn) style.

    Returns the actual font family, falling back to DejaVu Sans if Lato
    isn't installed. Does not install or share any font files.
    """
    from cycler import cycler
    import matplotlib as mpl
    from matplotlib import font_manager

    try:
        font_manager.findfont(DEFAULT_FONT, fallback_to_default=False)
        font_family = DEFAULT_FONT
    except (ValueError, RuntimeError):
        font_family = FALLBACK_FONT

    if use_seaborn:
        import seaborn as sns
        sns.set_theme(style="whitegrid", palette=list(BRAND_COLOR_SEQUENCE),
                      font=font_family, font_scale=1.0)

    mpl.rcParams.update({
        "font.family": font_family,
        "font.size": 11,
        "axes.titlesize": 16,
        "axes.titleweight": "semibold",
        "axes.titlecolor": BRAND_COLORS["navy"],
        "axes.labelsize": 12,
        "axes.labelcolor": BRAND_COLORS["text"],
        "axes.edgecolor": BRAND_COLORS["grid"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.facecolor": BRAND_COLORS["white"],
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": BRAND_COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": BRAND_COLORS["text"],
        "ytick.color": BRAND_COLORS["text"],
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": BRAND_COLORS["white"],
        "figure.figsize": (9.4, 5.2),
        "figure.dpi": 120,
        # Establish readable default colors for annotations,
        # numerical labels, legends, and figure-level text.
        "text.color": BRAND_COLORS["text"],
        "legend.labelcolor": BRAND_COLORS["text"],
        "figure.titlecolor": BRAND_COLORS["navy"],
        "savefig.dpi": 180,
        "savefig.facecolor": BRAND_COLORS["white"],
        "axes.prop_cycle": cycler(color=BRAND_COLOR_SEQUENCE),
        "lines.linewidth": 2.5,
    })
    return font_family


def semantic_color(label: str, color_map: dict[str, str], *,
                   default: str | None = None) -> str:
    """Look up a stable semantic color without silently inventing one."""
    if default is None:
        default = BRAND_COLORS["neutral"]
    return color_map.get(label, default)


__all__ = [
    "BRAND_NAME", "BRAND_VERSION", "DEFAULT_WIDTH", "DEFAULT_HEIGHT",
    "DEFAULT_FONT", "BRAND_COLORS", "BRAND_COLOR_SEQUENCE",
    "BRAND_DIVERGING_SEQUENCE", "BRAND_MAP_COLORS", "BRAND_PLOTLY_TEMPLATE",
    "STEERING_COLORS", "STATE_COLORS", "ROLE_COLORS", "OUTCOME_COLORS",
    "team_theme", "enable_altair", "enable", "sized", "altair_scale",
    "steering_scale", "outcome_scale", "enable_plotly", "enable_matplotlib",
    "semantic_color",
]
