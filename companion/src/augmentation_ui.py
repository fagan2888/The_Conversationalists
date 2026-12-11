"""
Prompt augmentation controls, presentation capture and diagnostics.

HIGH-LEVEL OVERVIEW
-------------------
Connect user-facing steering guidance to the request-scoped
augmentation mechanism without altering the conversational
transcript or frozen recommendation decisions.

DATA FLOW
---------
Rendered recommendation record
    -> compact presentation snapshot
    -> submission-time augmentation snapshot
    -> conversational response generation
    -> response-level transparency and developer diagnostics.

INVARIANTS
----------
- Capture only guidance presented in the active workspace.
- Never reconstruct recommendations during prompt submission.
- Never apply guidance across conversation or task boundaries.
- Preserve historical augmentation when the active mode changes.
- Distinguish provider acknowledgement from behavioral compliance.
"""

import streamlit as st

from .conversation_state import current_task_turns

from .prompt_augmentation import (
    ADVISORY_MODE,
    SUPPORTED_MODES,
    MODE_LABELS,
    MODE_DESCRIPTIONS,
    build_augmentation_snapshot,
)


# ============================================================
# 1. STEERING MODE CONTROL
# ============================================================

def render_steering_mode(*, disabled=False):
    """Render the session-level steering mode selector."""
    return st.radio(
        "Steering mode",
        options=SUPPORTED_MODES,
        index=0,
        format_func=lambda mode: MODE_LABELS[mode],
        horizontal=True,
        key="steering_mode",
        disabled=disabled,
        help=(
            f"Advisory: {MODE_DESCRIPTIONS[ADVISORY_MODE]}\n\n"
            f"Augmented: {MODE_DESCRIPTIONS['augmented']}\n\n"
            "Changing modes does not reset your conversation "
            "or analytical history."
        ),
    )


# ============================================================
# 2. CURRENT RECOMMENDATION PRESENTATION
# ============================================================

def capture_presentation(state, record, layout_mode):
    """
    Capture the identity of guidance rendered in the workspace.

    Both desktop Overview and mobile Conversation render all
    available messages in the selected recommendation record.

    Store only compact presentation metadata, not the complete
    recommendation decision or its potentially large diagnostics.

    Cumulative display history alone does not establish current
    presentation.
    """
    if not record or record.get("status") != "ready":
        return None

    if record.get("task_id") != state["task_id"]:
        return None

    visible_ids = [
        message["recommendation_id"]
        for message in record.get("messages", [])
    ]

    if not visible_ids:
        return None

    if not set(visible_ids).issubset(
        set(record.get("displayed_ids", []))
    ):
        return None

    return {
        "conversation_id": state["conversation_id"],
        "task_id": state["task_id"],
        "source_position": record["position"],
        "guidance_for_position": record["guidance_for_position"],
        "layout_mode": layout_mode,
        "visible_ids": visible_ids,
    }


# ============================================================
# 3. SUBMISSION-TIME AUGMENTATION
# ============================================================

def prepare_submission_augmentation(
    state,
    *,
    mode,
    layout_mode,
    presentation,
    allow_visible=True,
):
    """
    Prepare augmentation before registering the new user turn.

    Retrieve the previously captured recommendation rather
    than synchronizing or selecting a new recommendation.

    The presentation snapshot comes from the preceding
    rendered workspace, not a future assistant response.
    """
    task_id = state["task_id"]
    turns = current_task_turns(state)
    task_position = len(turns) + 1

    record = None

    if not turns:
        record = (
            state.get("recommendation_openings", {})
            .get(task_id)
        )

    elif turns[-1]["status"] == "complete":
        record = turns[-1].get("recommendation_analysis")

    visible_ids = []

    if (
        allow_visible
        and presentation
        and presentation.get("conversation_id")
        == state["conversation_id"]
        and presentation.get("task_id") == task_id
        and presentation.get("source_position")
        == task_position - 1
        and presentation.get("guidance_for_position")
        == task_position
        and presentation.get("layout_mode") == layout_mode
    ):
        visible_ids = presentation.get("visible_ids", [])

    return build_augmentation_snapshot(
        record,
        mode=mode,
        task_id=task_id,
        task_position=task_position,
        visible_ids=visible_ids,
    )


# ============================================================
# 4. RESPONSE-LEVEL AUGMENTATION TRANSPARENCY
# ============================================================

def render_response_augmentation(turn):
    """
    Expose the exact augmentation associated with a response.

    Render a compact information popover only when the provider
    returned a response to an augmented request.

    The original prompt and additional instructions remain
    separate, reflecting the actual request architecture.
    """
    snapshot = turn.get("augmentation_analysis") or {}
    metadata = turn.get("response_metadata") or {}

    if (
        snapshot.get("status") != "prepared"
        or not metadata.get("augmentation_acknowledged")
    ):
        return

    with st.popover(
        "Steering augmentation",
        icon=":material/info:",
    ):
        st.markdown("**Response augmentation**")

        st.caption("Original user prompt")

        st.code(
            turn["user_prompt"],
            language=None,
            wrap_lines=True,
        )

        groups = snapshot.get("instruction_groups", [])

        if groups:
            labels = [
                " + ".join(group)
                for group in groups
            ]

            st.caption(
                f"Targeted guidance: {' · '.join(labels)}"
            )

        st.caption("Additional instructions supplied to the assistant")

        st.code(
            snapshot["instruction"],
            language=None,
            wrap_lines=True,
        )

        st.caption(
            "Your original prompt was not modified. "
            "These additional instructions applied only to "
            "this response request. The assistant may omit "
            "guidance that is not relevant to your task."
        )


# ============================================================
# 5. DEVELOPER / QA DIAGNOSTICS
# ============================================================

def render_augmentation_qa(turn):
    """Inspect captured augmentation without recomputing guidance."""
    with st.expander("Prompt Augmentation"):
        snapshot = turn.get("augmentation_analysis")

        if snapshot is None:
            st.caption(
                "No augmentation record was captured for this turn."
            )
            return

        metadata = turn.get("response_metadata") or {}

        attempt = turn.get("last_augmentation_attempt") or {}

        st.markdown("**Submission-time configuration**")

        st.json({
            "augmentation_version":
                snapshot.get("augmentation_version"),
            "mode":
                snapshot.get("mode"),
            "status":
                snapshot.get("status"),
            "task_id":
                snapshot.get("task_id"),
            "source_position":
                snapshot.get("source_position"),
            "target_position":
                snapshot.get("task_position"),
            "recommendation_engine_version":
                snapshot.get("recommendation_engine_version"),
            "recommendation_ids":
                snapshot.get("recommendation_ids", []),
            "recommendation_groups":
                snapshot.get("recommendation_groups", []),
            "target_tactics":
                snapshot.get("target_tactics", []),
            "instruction_groups":
                snapshot.get("instruction_groups", []),
        })

        st.markdown("**Original user prompt**")

        st.code(
            turn["user_prompt"],
            language=None,
            wrap_lines=True,
        )

        st.markdown("**Exact augmentation instructions**")

        instruction = snapshot.get("instruction", "")

        if instruction:
            st.code(
                instruction,
                language=None,
                wrap_lines=True,
            )
        else:
            st.caption("No augmentation instruction prepared.")

        st.markdown("**Latest response attempt**")

        st.json({
            "response_attempt_number":
                turn.get("response_attempt_number"),
            "augmentation_requested":
                attempt.get(
                    "augmentation_requested",
                    metadata.get("augmentation_requested"),
                ),
            "augmentation_acknowledged":
                attempt.get(
                    "augmentation_acknowledged",
                    metadata.get("augmentation_acknowledged"),
                ),
            "augmentation_instruction_bytes":
                attempt.get(
                    "augmentation_instruction_bytes",
                    metadata.get("augmentation_instruction_bytes"),
                ),
            "context_metadata":
                turn.get("llm_context_metadata"),
            "prompt_tokens":
                metadata.get("prompt_tokens"),
            "completion_tokens":
                metadata.get("completion_tokens"),
            "total_tokens":
                metadata.get("total_tokens"),
        })

        st.caption(
            "Request acknowledgement establishes receipt of a "
            "provider response, not compliance with the guidance "
            "or adoption of a steering tactic by the user."
        )