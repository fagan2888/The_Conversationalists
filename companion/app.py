"""
Conversational Steering Companion.

Primary Streamlit application entry point.

Responsibilities
----------------
- Initialize the application and browser session.
- Render the conversational workspace.
- Manage user-initiated conversation and task boundaries.
- Accept user prompts and stream hosted LLM responses.
- Recover from failed or interrupted response generation.
- Provide a dedicated workspace for steering analytics.
- Display development-stage inference diagnostics.

Architecture
------------
The application coordinates three independent components:

    config.py
        Centralized application and inference configuration.

    conversation_state.py
        Conversation, task, and turn lifecycle management.

    chat_provider.py
        Hosted LLM inference and technical metadata extraction.

The Steering Companion's analytical components will be integrated
without making the conversational LLM dependent on steering
predictions or recommendations.

Streamlit Execution Model
------------------------
Streamlit reruns this script in response to widget interactions.

Conversation state is retained in st.session_state so that
ordinary reruns do not recreate conversations or repeat completed
LLM requests.

Each user prompt is registered before generation begins. Turn
status determines whether a response should be requested, rendered
from existing history, or recovered after a failure.
"""
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

# Make shared repository-level modules available in both
# local and hosted Streamlit environments.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import streamlit as st

from src.public_access import (
    PUBLIC_MODE,
    MAX_PROMPT_CHARS,
    MAX_CONVERSATION_TURNS,
    reserve_prompt_attempt,
    log_current_exception,
)
from src.provider_budget import PublicRequestBlocked
from src.config import (
    APP_NAME,
    LLM_API_KEY,
    LLM_PROVIDER,
    MODEL_DISPLAY_NAME,
)

from src.chat_provider import (
    ChatProvider,
    ResponseMetadata,
    CONTEXT_POLICY,
)
from src.augmentation_response import (
    STEERING_RESPONSE_CONTRACT_VERSION,
    stream_steering_response,
)

from src.conversation_state import (
    new_id,
    create_conversation,
    start_new_task,
    current_task_turns,
    submit_prompt,
    build_llm_history,
    complete_turn,
    fail_turn,
)

from threading import Lock

from src.steering_service import SteeringService
from src.steering_ui import render_steering_companion
from src.recommendation_service import (
    synchronize_recommendations,
)
from src.recommendation_ui import (
    render_mobile_guidance,
)
from src.augmentation_ui import (
    render_recommendation_intelligence,
    render_steering_mode,
    capture_presentation,
    prepare_submission_augmentation,
    render_response_augmentation,
)

from src.contextual_service import (
    synchronize_active_recommendations,
)

from src.conversation_state import utc_now

from src.event_log import (
    record_event,
    summarize_events,
    export_events,
)

from time import perf_counter

from src.dsat_service import DSATService

from src.aggravation import (
    verify_specification,
    aggravation_for_turn,
)

from src.research_export import (
    export_research_json,
    export_diagnostic_json,
)
from src.synthetic_workspace import (
    SUPPORTED_TURN_COUNTS,
    build_synthetic_workspace,
)
# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

# Configure the browser tab and available workspace width.
# Wide layout accommodates the conversational interface and
# the parallel Steering Companion panel.
st.set_page_config(
    page_title=APP_NAME,
    page_icon="💬",
    layout="wide",
)

# Validate essential configuration before initializing the
# conversational workspace.
#
# Do not display the actual API key or sensitive configuration
# values in the application.
if not LLM_API_KEY:

    st.error(
        "Groq API credentials are missing. "
        "Configure GROQ_API_KEY in the project .env file."
    )

    # Stop execution rather than rendering an interface that
    # cannot successfully generate assistant responses.
    st.stop()

# ============================================================
# SHARED ANALYTICAL RESOURCES
# ============================================================

@st.cache_resource(show_spinner=False)
def get_steering_service():
    """
    Initialize the frozen classifier once per server cache.

    Streamlit reruns must not repeatedly deserialize the fitted
    preprocessing pipeline and SVM classifier.

    The cached service is shared across browser sessions, but
    conversation state and analytical outputs remain specific
    to each individual session.

    A lock serializes access to the shared inference resource
    as a precaution during concurrent requests.
    """

    return SteeringService(), Lock()

# ============================================================
# CACHED CONVERSATIONAL OUTCOME RESOURCES
# ============================================================

@st.cache_resource(show_spinner=False)
def get_dsat_service():
    """
    Load and verify the frozen FBK-03 feedback detector.

    Reuse the fitted model across Streamlit reruns and sessions.
    The lock protects shared inference during concurrent requests.

    Conversation-specific predictions are never stored in this
    shared resource.
    """

    return DSATService(), Lock()


@st.cache_resource(show_spinner=False)
def get_aggravation_specification():
    """
    Verify the published 3.1.2 measurement specification once.

    Keep specification verification separate from DSAT loading
    so that a measurement failure does not disable the detector.
    """

    return verify_specification()
# ============================================================
# 2. INITIALIZE AND RECOVER SESSION STATE
# ============================================================

# ------------------------------------------------------------
# Session initialization
# ------------------------------------------------------------

# Generate the session identifier only once for the current
# Streamlit session. Ordinary widget interactions should not
# create new session identities.
if "session_id" not in st.session_state:
    st.session_state.session_id = new_id()

# Keep usage restrictions independent of conversation resets.
if "public_prompt_attempts" not in st.session_state:
    st.session_state.public_prompt_attempts = []

public_prompt_attempts = (
    st.session_state.public_prompt_attempts
)

# Public sessions cannot enter or retain a synthetic workspace.
if PUBLIC_MODE:
    st.session_state.pop("synthetic_workspace", None)

# Maintain event history independently of the active
# conversation so conversation resets do not erase QA records.

if "qa_events" not in st.session_state:
    st.session_state.qa_events = []

events = st.session_state.qa_events

# Initialize the first conversation only when no existing
# conversation is present in session state.
# Initialize the first conversation and capture its creation.

if "conversation" not in st.session_state:

    st.session_state.conversation = create_conversation(
        st.session_state.session_id
    )

    record_event(
        events,
        st.session_state.conversation,
        "conversation_started",
    )

# Obtain a reference to the persistent conversation dictionary.
# Changes to this object update the conversation retained in
# Streamlit session state.
# ============================================================
# LIVE AND SYNTHETIC WORKSPACE SELECTION
# ============================================================

# Preserve the live conversation in its original session-state
# key. A synthetic workspace temporarily supplies an independent
# conversation and event history to the existing interface.

synthetic_workspace = st.session_state.get(
    "synthetic_workspace"
)

is_synthetic = synthetic_workspace is not None

if is_synthetic:

    state = synthetic_workspace["state"]

    events = synthetic_workspace["events"]

else:

    state = st.session_state.conversation

# Retrieve the most recent exchange, if one exists.
# Only the latest exchange can remain unresolved under the
# current sequential conversation design.
latest_turn = state["turns"][-1] if state["turns"] else None


# ------------------------------------------------------------
# Interrupted response recovery
# ------------------------------------------------------------

# If a script rerun begins while the previous turn still has
# a "generating" status, treat that generation as interrupted.
#
# Do not automatically issue another API request. Automatic
# repetition could duplicate inference attempts and consume
# additional API allowance without explicit user approval.
if latest_turn and latest_turn["status"] == "generating":

    fail_turn(
        latest_turn,
        "Response generation was interrupted.",
    )

    record_event(
        events,
        state,
        "response_failed",
        turn=latest_turn,
        error_type="InterruptedGeneration",
    )


# ------------------------------------------------------------
# Derive application control states
# ------------------------------------------------------------

# A pending turn is eligible for response generation during
# the current script execution.
busy = (
    latest_turn is not None
    and latest_turn["status"] == "pending"
)

# An unresolved exchange prevents the submission of another
# prompt or the creation of a new analytical task.
#
# This includes pending, generating, and failed exchanges.
unresolved = (
    latest_turn is not None
    and latest_turn["status"] != "complete"
)

# ============================================================
# 3. APPLICATION HEADER AND CONVERSATION CONTROLS
# ============================================================

# Use a compact heading and consolidate provider identity
# and active task information into one caption.
st.header(APP_NAME)
if PUBLIC_MODE:
    st.caption(
        "**Research demonstration.** Prompts and relevant conversation "
        "history are processed by hosted AI models through Groq. "
        "Do not submit personal, confidential or sensitive information. "
        "AI-generated responses may be inaccurate. Usage limits apply. "
        "[Data processing information](https://console.groq.com/docs/your-data)"
    )

task_turn_count = len(current_task_turns(state))
conversation_turn_count = len(state["turns"])

task_turn_label = "turn" if task_turn_count == 1 else "turns"

conversation_turn_label = (
    "turn" if conversation_turn_count == 1 else "turns"
)

task_summary = (
    f"Task {state['task_number']} · "
    f"{task_turn_count} task {task_turn_label} · "
    f"{conversation_turn_count} conversation "
    f"{conversation_turn_label}"
)

if is_synthetic:
    st.caption(
        f"Scripted conversation · Local analytical inference"
        f" · {task_summary}"
    )

    st.warning(
        f"Synthetic QA Workspace · {len(state['turns'])} "
        "scripted user turns · No Groq requests"
    )

    # Preserve access to the live conversation independently
    # of Developer / QA Mode.
    with st.sidebar:
        st.caption("Your live conversation is preserved.")

        if st.button(
            "Return to live conversation",
            key="exit_synthetic_workspace",
            width="stretch",
        ):
            del st.session_state["synthetic_workspace"]
            st.rerun()
else:
    st.caption(
        f"{MODEL_DISPLAY_NAME} via {LLM_PROVIDER}"
        f" · {task_summary}"
    )

# ------------------------------------------------------------
# 3.1 Compact workspace toolbar
# ------------------------------------------------------------

control_1, control_2, control_3, control_4, control_5 = st.columns(
    [1.25, 1.25, 1.65, 1.5, 1.2],
    gap="small",
    vertical_alignment="bottom",
)

with control_1:
    if st.button(
        "New Conversation",
        disabled=(
            busy or is_synthetic
            or (PUBLIC_MODE and not state["turns"])
        ),
        width="stretch",
    ):
        record_event(events, state, "conversation_closed")
        if PUBLIC_MODE:
            events.clear()

        st.session_state.conversation = create_conversation(
            st.session_state.session_id
        )

        record_event(
            events,
            st.session_state.conversation,
            "conversation_started",
        )

        st.rerun()

with control_2:
    if st.button(
        "Start New Task",
        disabled=(
            unresolved or is_synthetic
            or (PUBLIC_MODE and not current_task_turns(state))
        ),
        width="stretch",
    ):
        start_new_task(state)
        record_event(events, state, "task_started")
        st.rerun()

with control_3:
    recommendation_intelligence = (
        render_recommendation_intelligence(
            disabled=unresolved or is_synthetic,
        )
    )

with control_4:
    steering_mode = render_steering_mode(
        disabled=unresolved or is_synthetic,
    )

with control_5:
    layout_mode = st.selectbox(
        "Workspace layout",
        options=["Desktop", "Mobile"],
        index=0,
        key="workspace_layout",
        help=(
            "Desktop displays the conversation and Companion "
            "side by side. Mobile provides full-width navigation."
        ),
    )

# ------------------------------------------------------------
# 3.2 Developer settings
# ------------------------------------------------------------

# Public visitors cannot enable research diagnostics.
# The permission is determined by server configuration.
qa_enabled = False

if not PUBLIC_MODE:

    with st.sidebar:
        st.markdown("### Developer Settings")

        qa_enabled = st.checkbox(
            "Developer / QA Mode",
            value=False,
            key="developer_qa_mode",
            help=(
                "Inspect captured analytical inputs, predictions, "
                "performance and research provenance."
            ),
        )

# ============================================================
# 4. MAIN WORKSPACE LAYOUT
# ============================================================

# Preserve the established workspace dimensions and behavior.
# Layout preference is now selected in the header toolbar.

CHAT_TRANSCRIPT_HEIGHT = 650
PROMPT_COMPOSER_ALLOWANCE = 70

COMPANION_HEIGHT = (
    CHAT_TRANSCRIPT_HEIGHT
    + PROMPT_COMPOSER_ALLOWANCE
)

MOBILE_TRANSCRIPT_HEIGHT = 360

is_mobile = layout_mode == "Mobile"

# ------------------------------------------------------------
# Desktop workspace
# ------------------------------------------------------------

if not is_mobile:

    chat_column, companion_column = st.columns(
        [3, 2]
    )

    transcript_height = CHAT_TRANSCRIPT_HEIGHT

    companion_height = COMPANION_HEIGHT

    show_chat = True

    show_companion = True


# ------------------------------------------------------------
# Mobile workspace
# ------------------------------------------------------------

else:

    # Native Streamlit tabs provide full-width navigation.
    #
    # Track the selected tab so recommendations are not
    # recorded as presented merely because an inactive
    # Companion tab exists.

    chat_column, companion_column = st.tabs(
        ["Conversation", "Companion"],
        key="mobile_workspace_tab",
        on_change="rerun",
    )

    transcript_height = MOBILE_TRANSCRIPT_HEIGHT

    companion_height = "content"

    show_chat = chat_column.open

    show_companion = companion_column.open

# ============================================================
# CURRENT RECOMMENDATION PRESENTATION
# ============================================================

# Preserve the preceding rendered presentation for submission.
# A new Streamlit run must not retroactively change the guidance
# that was available when the user submitted their prompt.
previous_presentation = st.session_state.get(
    "next_prompt_presentation"
)

# Populated only by a workspace that actually renders guidance.
presented_record = None

# ============================================================
# 5. CONVERSATIONAL WORKSPACE
# ============================================================

with chat_column:

    # Mobile navigation already identifies the workspace,
    # so avoid repeating the heading unnecessarily.

    if not is_mobile:
        st.subheader("Conversation")

    # Use a fixed-height scrollable container so that long
    # conversations do not continually push the prompt
    # composer farther down the page.
    transcript = st.container(
        height=transcript_height,
        border=True,
    )

    with transcript:

        # ----------------------------------------------------
        # 5.1 Empty conversation state
        # ----------------------------------------------------

        # Provide introductory guidance before the first
        # user prompt has been submitted.
        if not state["turns"]:

            st.markdown(
                "Start a conversation by describing "
                "what you would like to accomplish."
            )

        # ----------------------------------------------------
        # 5.2 Render existing conversation history
        # ----------------------------------------------------

        previous_task_id = None

        for turn in state["turns"]:
            if turn["task_id"] != previous_task_id:
                st.caption(
                    f"Task starting at conversation turn "
                    f"{turn['conversation_position']}"
                )

                previous_task_id = turn["task_id"]

            # Distinguish analytical task position from continuous
            # conversation position without changing the user text.
            with st.chat_message("user"):
                st.caption(
                    f"Task turn {turn['task_position']} · "
                    f"Conversation turn "
                    f"{turn['conversation_position']}"
                )

                st.markdown(turn["user_prompt"])

            if turn["status"] == "complete":
                with st.chat_message("assistant"):
                    st.markdown(turn["assistant_response"])

                    metadata = turn["response_metadata"] or {}

                    if metadata.get("finish_reason") == "length":
                        st.caption(
                            "Response reached the configured token limit."
                        )

                    # Expose historical augmentation only when
                    # the corresponding request was acknowledged.
                    render_response_augmentation(turn)

            elif turn["status"] == "failed":
                st.warning(
                    turn["error"] or "Response unavailable."
                )
        # ----------------------------------------------------
        # 5.3 Generate a pending assistant response
        # ----------------------------------------------------

        # Only a pending exchange is eligible for inference.
        # Completed exchanges are rendered from history,
        # while failed exchanges require an explicit retry.
        if busy:

            # Transition the turn before initiating the
            # external request.
            #
            # If the script is interrupted, the next rerun
            # can detect the unfinished generation attempt.
            latest_turn["status"] = "generating"
            # Assign a distinct attempt number while preserving
            # the original user-turn identity across retries.

            latest_turn["response_attempt_number"] = (
                latest_turn.get("response_attempt_number", 0)
                + 1
            )

            record_event(
                events,
                state,
                "response_attempt_started",
                turn=latest_turn,
            )

            # ------------------------------------------------
            # Execute prediction-time steering analysis
            # ------------------------------------------------

            # Analyze each user submission once.
            #
            # Retrying a failed conversational LLM response
            # reuses the previously captured steering result
            # rather than treating the retry as a new user turn.
            if "steering_analysis" not in latest_turn:

                try:

                    # Retrieve the cached analytical service.
                    service, inference_lock = (
                        get_steering_service()
                    )

                    # Protect the shared fitted classifier
                    # against concurrent inference requests.
                    with inference_lock:

                        analysis = service.analyze_turn(
                            state,
                            latest_turn["turn_id"],
                        )

                    # Record when this analytical result was
                    # captured for subsequent QA inspection.
                    analysis["captured_at"] = utc_now()

                    # Retain the actual prediction-time inputs
                    # and outputs in the existing turn record.
                    latest_turn["steering_analysis"] = analysis

                except Exception as exc:

                    # Steering inference is advisory.
                    # Its failure must not prevent the user
                    # from receiving an ordinary LLM response.
                    #
                    # Store an explicit failure state rather
                    # than fabricating negative predictions.

                    # Print the complete exception traceback to the backend
                    # terminal for local development and troubleshooting.
                    # Do not expose detailed exceptions in the user interface.
                    log_current_exception()

                    latest_turn["steering_analysis"] = {
                        "prediction": {
                            "inference_status": "failed",
                        },
                        "error_type": type(exc).__name__,
                        "captured_at": utc_now(),
                    }

            # =================================================
            # CONVERSATIONAL OUTCOME ANALYTICS
            # =================================================
            #
            # Execute DSAT and Aggravation after steering
            # classification but before the current assistant
            # response becomes available.
            #
            # Store each result independently so that failure
            # in one analytical component does not disable
            # the others or interrupt ordinary conversation.

            # -------------------------------------------------
            # 1. Expressed-dissatisfaction detection (DSAT)
            # -------------------------------------------------

            # Analyze each submitted user prompt only once.
            # LLM retries reuse the original analytical result.

            if "dsat_analysis" not in latest_turn:

                try:

                    dsat_service, dsat_lock = get_dsat_service()

                    with dsat_lock:

                        dsat_analysis = dsat_service.analyze_turn(
                            state,
                            latest_turn["turn_id"],
                        )

                    # Retain the actual prediction-time result
                    # for longitudinal measurement and QA.
                    dsat_analysis["captured_at"] = utc_now()

                    latest_turn["dsat_analysis"] = dsat_analysis

                except Exception as exc:

                    # Backend diagnostics for local development.
                    log_current_exception()

                    # Unavailable inference is not a negative
                    # DSAT classification. Preserve missingness.
                    latest_turn["dsat_analysis"] = {
                        "inference_status": "failed",
                        "dsat_status": "unavailable",
                        "dsat_score": None,
                        "dsat_pred": None,
                        "dsat_uncertain": None,
                        "error_type": type(exc).__name__,
                        "captured_at": utc_now(),
                    }

            # -------------------------------------------------
            # 2. Trailing Aggravation measurement
            # -------------------------------------------------

            # DSAT must be attempted first, including cases
            # where the current observation is unavailable.

            if "aggravation_analysis" not in latest_turn:

                try:

                    # Verify the frozen measurement contract.
                    # Subsequent calls reuse the cached result.
                    get_aggravation_specification()

                    measurement_start = perf_counter()

                    aggravation_analysis = aggravation_for_turn(
                        state,
                        latest_turn["turn_id"],
                    )

                    # Measure aggregation latency separately
                    # from model initialization and inference.
                    aggravation_analysis["calculation_ms"] = (
                        perf_counter() - measurement_start
                    ) * 1000

                    aggravation_analysis["captured_at"] = utc_now()

                    aggravation_analysis["measurement_status"] = "ok"

                    # Preserve the actual window and calculation.
                    # QA navigation must not recompute this value.
                    latest_turn["aggravation_analysis"] = (
                        aggravation_analysis
                    )

                except Exception as exc:

                    log_current_exception()

                    # A technical measurement failure must not
                    # become a fabricated zero-intensity result.
                    latest_turn["aggravation_analysis"] = {
                        "measurement_status": "failed",
                        "aggravation": None,
                        "aggravation_valid": False,
                        "error_type": type(exc).__name__,
                        "captured_at": utc_now(),
                    }

            # =================================================
            # NORMAL CONVERSATIONAL LLM GENERATION
            # =================================================

            # Reuse the augmentation snapshot captured when
            # this user prompt was submitted.
            #
            # Retries must not regenerate augmentation or adopt
            # recommendations produced by a later turn.
            augmentation = (
                    latest_turn.get("augmentation_analysis") or {}
            )

            augmentation_instruction = (
                augmentation.get("instruction", "")
                if augmentation.get("status") == "prepared"
                else ""
            )

            metadata = ResponseMetadata()
            provider = None
            raw_response_stream = None
            raw_augmented_chunks = []

            if augmentation_instruction:
                metadata.augmentation_contract_version = (
                    STEERING_RESPONSE_CONTRACT_VERSION
                )
                metadata.augmentation_contract_status = "not_observed"

            try:
                provider = ChatProvider()

                with st.chat_message("assistant"):
                    # Supply the complete original conversation
                    # history. The provider alone controls the
                    # bounded context transmitted to Groq.
                    full_history = build_llm_history(state)

                    raw_response_stream = provider.stream_response(
                        full_history,
                        metadata,
                        augmentation_instruction=augmentation_instruction,
                    )

                    response_stream = raw_response_stream

                    if augmentation_instruction:
                        response_stream = stream_steering_response(
                            response_stream,
                            metadata,
                            raw_augmented_chunks,
                        )

                    response = st.write_stream(response_stream)

                # --------------------------------------------
                # Validate the generated response
                # --------------------------------------------
                if not isinstance(response, str) or not response.strip():
                    raise RuntimeError(
                        "The provider returned no assistant text."
                    )

                if metadata.finish_reason not in {"stop", "length"}:
                    raise RuntimeError(
                        "The response stream did not complete normally."
                    )

                # --------------------------------------------
                # Persist the completed exchange
                # --------------------------------------------
                complete_turn(
                    latest_turn,
                    response,
                    asdict(metadata),
                )

                record_event(
                    events,
                    state,
                    "response_completed",
                    turn=latest_turn,
                    metadata=asdict(metadata),
                )

            except Exception as exc:
                log_current_exception()
                if isinstance(exc, PublicRequestBlocked):
                    error_message = str(exc)
                elif (
                        PUBLIC_MODE
                        and getattr(exc, "status_code", None) == 429
                ):
                    error_message = (
                        "The AI service has temporarily reached "
                        "its usage allowance. Please try again later."
                    )
                elif PUBLIC_MODE:
                    error_message = (
                        "The response is temporarily unavailable. "
                        "Please retry or discard the unresolved turn."
                    )
                else:
                    error_message = (
                        f"Response unavailable ({type(exc).__name__}). "
                        "Please retry or discard the unresolved turn."
                    )
                fail_turn(
                    latest_turn,
                    error_message,
                )

                record_event(
                    events,
                    state,
                    "response_failed",
                    turn=latest_turn,
                    metadata=asdict(metadata),
                    error_type=type(exc).__name__,
                    http_status=getattr(exc, "status_code", None),
                )

            finally:
                # --------------------------------------------
                # Capture actual provider context management
                # --------------------------------------------

                # The provider measures the request after adding
                # augmentation and applying its context budget.
                latest_turn["llm_context_metadata"] = {
                    "policy": CONTEXT_POLICY,
                    "total_messages": metadata.total_history_messages,
                    "transmitted_messages": (
                        metadata.transmitted_history_messages
                    ),
                    "omitted_messages": (
                        metadata.omitted_history_messages
                    ),
                    "truncated_messages": (
                        metadata.truncated_history_messages
                    ),
                    "context_reduced": metadata.context_reduced,
                    "transmitted_content_bytes": (
                        metadata.transmitted_content_bytes
                    ),
                    "context_budget_exceeded": (
                        metadata.context_budget_exceeded
                    ),
                }

                # Preserve the steering response contract outcome
                # independently of request transmission.
                contract_metadata = {
                    "augmentation_contract_version":
                        metadata.augmentation_contract_version,
                    "augmentation_contract_status":
                        metadata.augmentation_contract_status,
                    "augmentation_suppression_reason":
                        metadata.augmentation_suppression_reason,
                }

                # Preserve the latest attempt even when response
                # generation fails.
                latest_turn["last_augmentation_attempt"] = {
                    "response_attempt_number":
                        latest_turn["response_attempt_number"],
                    "augmentation_requested":
                        metadata.augmentation_requested,
                    "augmentation_acknowledged":
                        metadata.augmentation_acknowledged,
                    "augmentation_instruction_bytes":
                        metadata.augmentation_instruction_bytes,
                    **contract_metadata,
                }

                # Preserve the exact request and raw augmented output
                # separately from the visible conversation and scalar
                # operational measurements.
                latest_turn.setdefault(
                    "chat_request_attempts",
                    [],
                ).append({
                    "response_attempt_number": latest_turn.get(
                        "response_attempt_number"
                    ),
                    "turn_status": latest_turn["status"],
                    "request": (
                        provider.request_snapshot
                        if provider is not None
                        else None
                    ),
                    "acknowledged": (
                        provider.request_acknowledged
                        if provider is not None
                        else False
                    ),
                    "finish_reason": metadata.finish_reason,
                    **contract_metadata,
                    "raw_augmented_response": (
                        "".join(raw_augmented_chunks)
                        if augmentation_instruction
                        else None
                    ),
                })

                # Explicitly close the underlying stream, including
                # interrupted or partially consumed responses.
                try:
                    if raw_response_stream is not None:
                        raw_response_stream.close()

                finally:
                    if provider is not None:
                        provider.close()

            # Refresh the transcript, composer and Companion.
            st.rerun()

    # --------------------------------------------------------
    # 5.4 Failed response recovery
    # --------------------------------------------------------

    # Display recovery controls only when the most recent
    # exchange has failed.
    #
    # Recovery is user-initiated rather than automatically
    # repeating the external API request.
    if latest_turn and latest_turn["status"] == "failed":

        retry_col, discard_col = st.columns(2)

        with retry_col:

            if st.button("Retry response"):

                rejection = None

                if PUBLIC_MODE:
                    rejection = reserve_prompt_attempt(
                        public_prompt_attempts,
                        latest_turn["user_prompt"],
                        len(state["turns"]),
                        retry=True,
                    )

                if rejection:

                    st.warning(rejection)

                else:

                    # Preserve the original prompt and identity.
                    latest_turn["status"] = "pending"
                    latest_turn["error"] = None

                    record_event(
                        events,
                        state,
                        "response_retried",
                        turn=latest_turn,
                    )

                    st.rerun()

        with discard_col:

            if st.button("Discard unresolved turn"):

                # Remove the most recent unresolved exchange.
                # Earlier completed conversation history
                # remains unchanged.
                #
                # Preserve the discarded turn's identifiers
                # before removing it from conversation state.

                record_event(
                    events,
                    state,
                    "turn_discarded",
                    turn=latest_turn,
                )

                state["turns"].pop()

                st.rerun()

    # --------------------------------------------------------
    # MOBILE NEXT-PROMPT GUIDANCE
    # --------------------------------------------------------

    if is_mobile and show_chat and not unresolved:
        try:
            mobile_recommendation = (
                synchronize_active_recommendations(
                    state,
                    recommendation_intelligence,
                )
            )

            presented_record = render_mobile_guidance(
                mobile_recommendation,
                state=state,
                intelligence=recommendation_intelligence,
            )

        except Exception:
            log_current_exception()
            presented_record = None

    # --------------------------------------------------------
    # 5.5 Prompt composer
    # --------------------------------------------------------

    conversation_limit_reached = (
        PUBLIC_MODE
        and len(state["turns"]) >= MAX_CONVERSATION_TURNS
    )

    if conversation_limit_reached:

        st.caption(
            "This conversation has reached the public "
            "demonstration limit of 30 turns. "
            "Start a new conversation to continue."
        )

    prompt = st.chat_input(
        "What would you like to accomplish?",
        disabled=(
            unresolved
            or is_synthetic
            or conversation_limit_reached
        ),
        max_chars=(
            MAX_PROMPT_CHARS if PUBLIC_MODE else None
        ),
        key="prompt_composer",
    )

    # Validate incoming prompts on the server before creating
    # a turn or executing analytical inference.
    if PUBLIC_MODE and prompt:
        if unresolved or is_synthetic or not show_chat:
            prompt = None

        else:
            rejection = reserve_prompt_attempt(
                public_prompt_attempts,
                prompt,
                len(state["turns"]),
            )

            if rejection:
                st.warning(rejection)
                prompt = None

    if (
            prompt
            and prompt.strip()
            and not is_synthetic
            and not unresolved
            and show_chat
    ):
        navigation_key = (
            f"companion_view_{state['conversation_id']}"
        )

        allow_visible = (
                is_mobile
                or st.session_state.get(navigation_key) == "Overview"
        )

        try:
            augmentation_snapshot = (
                prepare_submission_augmentation(
                    state,
                    mode=steering_mode,
                    layout_mode=layout_mode,
                    presentation=previous_presentation,
                    allow_visible=allow_visible,
                    intelligence=recommendation_intelligence,
                )
            )

        except Exception:
            log_current_exception()

            augmentation_snapshot = (
                prepare_submission_augmentation(
                    state,
                    mode="advisory",
                    layout_mode=layout_mode,
                    presentation=None,
                    allow_visible=False,
                    intelligence=recommendation_intelligence,
                )
            )

            augmentation_snapshot["mode"] = steering_mode
            augmentation_snapshot["status"] = "preparation_failed"

        submitted_turn = submit_prompt(state, prompt)

        submitted_turn["augmentation_analysis"] = (
            augmentation_snapshot
        )

        st.session_state.pop(
            "next_prompt_presentation",
            None,
        )

        record_event(
            events,
            state,
            "prompt_submitted",
            turn=submitted_turn,
        )

        st.rerun()

# ============================================================
# 6. STEERING COMPANION WORKSPACE
# ============================================================

if show_companion:
    with companion_column:
        if not is_mobile:
            st.subheader("Steering Companion")

        with st.container(
            height=companion_height,
            border=True,
            gap="xsmall",
        ):
            companion_recommendation = render_steering_companion(
                state,
                qa_enabled=qa_enabled,
                intelligence=recommendation_intelligence,
            )

            if not is_mobile:
                presented_record = companion_recommendation

# Capture the active guidance only after it has been rendered.
if not is_synthetic and not unresolved and show_chat:
    st.session_state["next_prompt_presentation"] = (
        capture_presentation(
            state,
            presented_record,
            layout_mode,
            recommendation_intelligence,
        )
    )
else:
    st.session_state["next_prompt_presentation"] = None

# ============================================================
# 7. DEVELOPMENT DIAGNOSTICS
# ============================================================

# Keep technical diagnostics separate from the primary
# conversational and analytical interfaces.
#
# This sidebar supports local development and early
# validation. It is not a substitute for structured
# production observability or research event logging.
with st.sidebar:

    if qa_enabled:

        st.header("Session Diagnostics")

        # --------------------------------------------------------
        # 7.1 Provider and model configuration
        # --------------------------------------------------------

        st.caption(f"Provider: {LLM_PROVIDER}")
        st.caption(f"Model: {MODEL_DISPLAY_NAME}")

        # --------------------------------------------------------
        # 7.2 Completed conversation exchanges
        # --------------------------------------------------------

        # Exclude pending, interrupted, and failed exchanges from
        # successful response counts and performance summaries.
        completed_turns = [
            turn
            for turn in state["turns"]
            if turn["status"] == "complete"
        ]

        st.metric(
            "Completed exchanges",
            len(completed_turns),
        )

        # --------------------------------------------------------
        # 7.3 Most recent successful inference
        # --------------------------------------------------------

        if completed_turns:

            # Retrieve technical metadata from the most recent
            # successfully completed exchange.
            metadata = (
                completed_turns[-1]["response_metadata"] or {}
            )

            latency = metadata.get("latency_seconds")
            first_token = metadata.get("time_to_first_token")
            tokens = metadata.get("total_tokens")

            # Total elapsed response generation time.
            # Report unavailable measurements explicitly rather
            # than presenting misleading zero values.
            st.metric(
                "Last response latency",
                f"{latency:.3f} s"
                if latency is not None
                else "Unavailable",
            )

            # Time until the first visible assistant text.
            # This is distinct from total generation latency.
            st.metric(
                "Time to first text",
                f"{first_token:.3f} s"
                if first_token is not None
                else "Unavailable",
            )

            # Provider-reported input and completion token usage.
            # This supports validation of free-tier consumption.
            st.metric(
                "Last response tokens",
                tokens if tokens is not None else "Unavailable",
            )

            # Display the model identifier actually reported by
            # the provider for this completed request.
            st.caption(
                f"Returned model: {metadata.get('model', 'Unknown')}"
            )

        # --------------------------------------------------------
        # 7.4 State identifiers
        # --------------------------------------------------------

        # Expose identifiers during development to verify that
        # conversation and task boundaries behave as intended.
        #
        # Collapse these by default to reduce interface clutter.
        # API credentials and other secrets are never displayed.
        with st.expander("Identifiers"):

            st.caption("Session ID")
            st.code(state["session_id"])

            st.caption("Conversation ID")
            st.code(state["conversation_id"])

            st.caption("Current task ID")
            st.code(state["task_id"])

            # ====================================================
            # 7.5 SESSION EVENT HISTORY
            # ====================================================

            with st.expander("Session Event History"):
                summary = summarize_events(events)

                if is_synthetic:
                    st.caption(
                        "Synthetic lifecycle events. No hosted "
                        "LLM requests are made."
                    )
                else:
                    st.caption(
                        "Operational history across conversations "
                        "in the current browser session."
                    )

                st.metric(
                    "Response attempts",
                    summary["response_attempts"],
                )

                success_rate = summary["response_success_rate"]

                st.metric(
                    "Response success rate",
                    f"{success_rate:.1%}"
                    if success_rate is not None
                    else "Unavailable",
                )

                st.metric(
                    "Failed attempts",
                    summary["failed_attempts"],
                )

                st.metric("Retries", summary["retries"])
                st.metric(
                    "Discarded turns",
                    summary["discarded_turns"],
                )

                # Count recorded terminal attempts independently
                # of the number of augmented user submissions.
                augmented_attempts = [
                    event
                    for event in events
                    if event["event_type"] in (
                        "response_completed",
                        "response_failed",
                    )
                       and event.get("augmentation_requested") is True
                ]

                acknowledged_attempts = sum(
                    event.get("augmentation_acknowledged") is True
                    for event in augmented_attempts
                )

                st.caption(
                    f"{len(augmented_attempts)} recorded augmented "
                    f"attempts · {acknowledged_attempts} acknowledged"
                )

                st.caption(
                    f"{summary['total_events']} events recorded"
                )

                # Inspect recent events without introducing
                # additional analytical computation.
                if events:
                    recent_events = []

                    for event in reversed(events[-20:]):
                        augmentation = (
                                event.get("augmentation") or {}
                        )

                        recent_events.append({
                            "Event": event["event_type"],
                            "Task turn": event["task_position"],
                            "Attempt": event["response_attempt"],
                            "Mode": augmentation.get("mode"),
                            "Augmentation": augmentation.get(
                                "status"
                            ),
                            "Requested": event.get(
                                "augmentation_requested"
                            ),
                            "Acknowledged": event.get(
                                "augmentation_acknowledged"
                            ),
                            "HTTP": event["http_status"],
                        })

                    st.dataframe(
                        recent_events,
                        hide_index=True,
                        width="stretch",
                    )

                event_filename = (
                    "companion_synthetic_events.json"
                    if is_synthetic
                    else "companion_session_events.json"
                )

                st.download_button(
                    "Export session events",
                    data=export_events(events),
                    file_name=event_filename,
                    mime="application/json",
                    key="export_session_events",
                    on_click="ignore",
                )

        # ====================================================
        # 7.6 CONSOLIDATED RESEARCH EXPORT
        # ====================================================

        with st.expander("Research & Diagnostic Export"):
            st.caption(
                f"{state['task_number']} tasks · "
                f"{len(state['turns'])} retained user turns"
            )

            export_mode = st.radio(
                "Export content",
                options=[
                    "Metadata only",
                    "Full diagnostic",
                ],
                index=0,
                key="research_export_mode",
                help=(
                    "Metadata-only exports exclude conversational "
                    "text. Full diagnostic exports include the "
                    "complete retained conversation, captured "
                    "model requests and analytical records."
                ),
            )

            full_diagnostic = export_mode == "Full diagnostic"

            if full_diagnostic:
                st.warning(
                    "Includes private conversation text, model "
                    "instructions and diagnostic information. "
                    "Review before sharing."
                )
            else:
                st.caption(
                    "Raw conversation text is excluded. Derived "
                    "measurements may still be sensitive."
                )

            try:
                # Serialize the current snapshot without performing
                # analytical inference or making hosted requests.
                #
                # The download button receives the current export
                # directly, removing the separate preparation step.
                if full_diagnostic:
                    export_data = export_diagnostic_json(
                        state,
                        events,
                    )

                    export_prefix = "companion_diagnostic"

                else:
                    export_data = export_research_json(
                        state,
                        events,
                    )

                    export_prefix = "companion_research"

                export_size = len(
                    export_data.encode("utf-8")
                )

                st.caption(
                    f"Export size: {export_size / 1024:.3f} KiB"
                )

                st.download_button(
                    "Download JSON",
                    data=export_data,
                    file_name=(
                        f"{export_prefix}_"
                        f"{state['conversation_id'][:8]}.json"
                    ),
                    mime="application/json",
                    key="download_research_export",
                    width="stretch",
                    on_click="ignore",
                )

            except Exception:
                log_current_exception()

                st.error(
                    "Export could not be prepared. "
                    "See the application terminal for details."
                )

        # ====================================================
        # 7.7 SYNTHETIC QA WORKSPACE
        # ====================================================

        # Generate controlled analytical workloads without
        # consuming hosted LLM resources.
        #
        # The original live conversation remains untouched.
        # Only switch workspaces after generation succeeds.

        with st.expander("Synthetic QA Workspace"):

            st.caption(
                "Generate scripted conversations using "
                "the real analytical services and "
                "recommendation engine."
            )

            st.caption(
                "No Groq requests are made. Recommendation "
                "presentation is simulated."
            )

            synthetic_turn_count = st.selectbox(
                "Number of user turns",
                options=SUPPORTED_TURN_COUNTS,
                index=0,
                key="synthetic_turn_count",
            )

            if synthetic_turn_count >= 100:

                st.caption(
                    "Long conversations may require "
                    "substantial local computation."
                )

            if is_synthetic:

                generation_seconds = state.get(
                    "synthetic_generation_seconds"
                )

                if generation_seconds is not None:

                    st.metric(
                        "Synthetic generation time",
                        f"{generation_seconds:.3f} s",
                    )

            if st.button(
                "Generate synthetic conversation",
                key="generate_synthetic_workspace",
                disabled=unresolved and not is_synthetic,
                width="stretch",
            ):

                # Preserve the current workspace until all
                # synthetic analytical processing succeeds.

                progress_bar = st.progress(
                    0,
                    text="Initializing analytical services...",
                )

                def update_synthetic_progress(
                    completed,
                    total,
                ):
                    """Report progress to the sidebar."""

                    # Reduce unnecessary frontend updates
                    # for larger synthetic workloads.

                    if (
                        completed == 1
                        or completed % 5 == 0
                        or completed == total
                    ):

                        progress_bar.progress(
                            completed / total,
                            text=(
                                f"Generating turn "
                                f"{completed}/{total}"
                            ),
                        )

                generated_workspace = None

                try:

                    # Reuse the same cached resources used
                    # by ordinary conversational inference.

                    steering_service, steering_lock = (
                        get_steering_service()
                    )

                    dsat_service, dsat_lock = (
                        get_dsat_service()
                    )

                    # Verify the frozen measurement contract
                    # before processing synthetic turns.

                    get_aggravation_specification()

                    generated_workspace = (
                        build_synthetic_workspace(
                            synthetic_turn_count,
                            steering_service=steering_service,
                            steering_lock=steering_lock,
                            dsat_service=dsat_service,
                            dsat_lock=dsat_lock,
                            progress_callback=(
                                update_synthetic_progress
                            ),
                        )
                    )

                except Exception:

                    log_current_exception()

                    progress_bar.empty()

                    st.error(
                        "Synthetic generation failed. "
                        "The existing conversation has "
                        "been preserved. See the terminal "
                        "for diagnostic details."
                    )

                if generated_workspace is not None:

                    st.session_state[
                        "synthetic_workspace"
                    ] = generated_workspace

                    st.rerun()