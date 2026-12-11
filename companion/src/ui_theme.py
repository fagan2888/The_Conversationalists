"""
Application-specific branding and presentation helpers.

HIGH-LEVEL OVERVIEW
-------------------
Adapt the shared project_branding.py standard to the
interactive Streamlit Steering Companion.

The repository-root branding module remains the canonical
source for semantic colors and research visualization styles.

This module adds application-specific presentation helpers
without duplicating the research palette.

DATA FLOW
---------
project_branding.py
        |
        v
ui_theme.py
        |
        +--> Steering tactic labels
        +--> Interactive profile charts
        +--> Steering trajectories
        +--> Outcome visualizations

DESIGN INVARIANTS
-----------------
- Preserve semantic tactic identity across every view.
- Keep colors consistent with research figures.
- Maintain legibility on light and dark surfaces.
- Never use color alone to convey analytical meaning.
- Keep rendering independent of analytical inference.
"""

from html import escape

import streamlit as st

from project_branding import (
    BRAND_COLORS,
    BRAND_COLOR_SEQUENCE,
    DEFAULT_FONT,
    STEERING_COLORS,
    ROLE_COLORS,
    OUTCOME_COLORS,
)

from .benchmark_service import TACTIC_CODES


# ============================================================
# 1. APPLICATION-SPECIFIC SEMANTIC EXTENSIONS
# ============================================================

# DSAT retains the original canonical coral mapping.
# Aggravation uses the secondary project blue to distinguish
# the rolling measurement from the underlying DSAT observations.

DSAT_COLOR = OUTCOME_COLORS["DSAT"]

AGGRAVATION_COLOR = BRAND_COLORS["blue"]

REFERENCE_COLOR = BRAND_COLORS["neutral"]


# ============================================================
# 2. COMPACT STEERING TACTIC LABELS
# ============================================================

def render_tactic_labels(
    labels: list,
    display_names: dict,
):
    """
    Render compact, semantically colored tactic labels.

    Use the canonical color for the accent and inherit text
    color from the active Streamlit theme.

    A text label always accompanies the colored accent,
    preserving meaning without relying on color perception.

    HTML is generated exclusively from escaped labels and
    trusted project palette values.
    """

    chips = []

    for label in labels:

        color = STEERING_COLORS.get(
            label,
            BRAND_COLORS["neutral"],
        )

        name = escape(
            display_names.get(label, label),
            quote=True,
        )

        code = escape(
            TACTIC_CODES.get(label, ""),
            quote=True,
        )

        # Avoid repeating abbreviated tactic names in compact
        # recommendation cards. Preserve full analytical labels.
        label_text = (
            f"<strong>{code}</strong>"
            if name == code
            else f"<strong>{code}</strong> · {name}"
        )

        chips.append(
            f"""
            <span style="
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 3px 8px;
                border: 1px solid {color};
                border-radius: 5px;
                font-size: 0.85rem;
                line-height: 1.35;
                max-width: 100%;
                overflow-wrap: anywhere;
            ">
                <span style="
                    display: inline-block;
                    flex-shrink: 0;
                    width: 8px;
                    height: 8px;
                    background-color: {color};
                    border: 1px solid #9AA8B6;
                    border-radius: 2px;
                "></span>
                <span>
                    {label_text}
                </span>
            </span>
            """
        )

    # Flex wrapping keeps multiple tactics readable on
    # narrower desktop panels and eventual mobile layouts.
    st.html(
        '<div style="display:flex; flex-wrap:wrap; gap:5px;">'
        + "".join(chips)
        + "</div>"
    )