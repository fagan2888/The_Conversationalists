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
import traceback
from dataclasses import asdict

import streamlit as st

from src.config import (
    APP_NAME,
    LLM_API_KEY,
    LLM_PROVIDER,
    MODEL_DISPLAY_NAME,
)

from src.chat_provider import (
    ChatProvider,
    ResponseMetadata,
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

from src.research_export import export_research_json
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

st.title(APP_NAME)

# Identify the active conversational provider or synthetic workspace.
if is_synthetic:
    st.caption("Scripted conversation · Local analytical inference")
    st.warning(
        f"Synthetic QA Workspace · {len(state['turns'])} "
        "scripted user turns · No Groq requests"
    )

    # Keep the exit control available even when QA Mode is disabled.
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
        f"Conversational AI powered by {MODEL_DISPLAY_NAME} "
        f"via {LLM_PROVIDER}"
    )

# Initialize conversation controls in both workspace modes.
control_1, control_2, control_3 = st.columns([1, 1, 4])

# ------------------------------------------------------------
# 3.1 New conversation
# ------------------------------------------------------------

with control_1:
    # Preserve operational history while replacing the live conversation.
    if st.button("New Conversation", disabled=busy or is_synthetic):
        record_event(events, state, "conversation_closed")

        st.session_state.conversation = create_conversation(
            st.session_state.session_id
        )

        record_event(
            events,
            st.session_state.conversation,
            "conversation_started",
        )
        st.rerun()

# ------------------------------------------------------------
# 3.2 New analytical task
# ------------------------------------------------------------

with control_2:
    # Reset the analytical boundary without discarding history.
    if st.button("Start New Task", disabled=unresolved or is_synthetic):
        start_new_task(state)
        record_event(events, state, "task_started")
        st.rerun()

# ------------------------------------------------------------
# 3.3 Active task summary
# ------------------------------------------------------------

with control_3:
    st.caption(
        f"Task {state['task_number']} · "
        f"{len(current_task_turns(state))} user turns"
    )

st.divider()

# ------------------------------------------------------------
# 3.4 Developer settings
# ------------------------------------------------------------

# Initialize QA visibility in both live and synthetic modes.
# This control changes presentation only; it does not trigger
# analytical inference or conversational LLM requests.
with st.sidebar:
    st.markdown("### Developer Settings")

    qa_enabled = st.checkbox(
        "Developer / QA Mode",
        value=False,
        key="developer_qa_mode",
        help=(
            "Inspect captured analytical inputs, predictions, "
            "performance, and research provenance."
        ),
    )
# ============================================================
# 4. MAIN WORKSPACE LAYOUT
# ============================================================

# Desktop retains the existing side-by-side workspace.
# Mobile provides independently navigable full-width views.
#
# Both layouts use the same conversation state, inference
# services, recommendation decisions and analytical modules.

CHAT_TRANSCRIPT_HEIGHT = 550

PROMPT_COMPOSER_ALLOWANCE = 70

COMPANION_HEIGHT = (
    CHAT_TRANSCRIPT_HEIGHT
    + PROMPT_COMPOSER_ALLOWANCE
)

MOBILE_TRANSCRIPT_HEIGHT = 360


# ------------------------------------------------------------
# Workspace layout preference
# ------------------------------------------------------------

layout_mode = st.radio(
    "Workspace layout",
    options=["Desktop", "Mobile"],
    index=0,
    horizontal=True,
    key="workspace_layout",
    label_visibility="collapsed",
    help=(
        "Desktop displays the conversation and Companion "
        "side by side. Mobile provides full-width navigation."
    ),
)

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

        # Track the task associated with the previously
        # rendered exchange so that task transitions can
        # be identified within the transcript.
        previous_task_id = None

        # Reconstruct the visible conversation from persistent
        # session state on every Streamlit rerun.
        #
        # Rendering an existing completed exchange must not
        # trigger another LLM request.
        for turn in state["turns"]:

            # Mark the beginning of each analytical task
            # without removing earlier conversation messages.
            if turn["task_id"] != previous_task_id:

                st.caption(
                    f"Task starting at conversation turn "
                    f"{turn['conversation_position']}"
                )

                previous_task_id = turn["task_id"]

            # Render the original user-submitted prompt.
            # Streamlit Markdown supports formatted text,
            # tables, and fenced code blocks.
            with st.chat_message("user"):

                st.markdown(turn["user_prompt"])

            # Display assistant responses only when the
            # corresponding exchange completed successfully.
            if turn["status"] == "complete":

                with st.chat_message("assistant"):

                    st.markdown(turn["assistant_response"])

                    # Response metadata may be unavailable.
                    # Use an empty dictionary as a safe fallback.
                    metadata = turn["response_metadata"] or {}

                    # A length-limited response is retained but
                    # identified as potentially truncated.
                    if metadata.get("finish_reason") == "length":

                        st.caption(
                            "Response reached the configured token limit."
                        )

            # Failed exchanges remain visible so that the user
            # understands which prompt requires recovery.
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
                    traceback.print_exc()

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
                    traceback.print_exc()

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

                    traceback.print_exc()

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
            #
            # Continue with the original, unmodified user prompt
            # regardless of analytical availability.

            # The provider updates this object incrementally
            # while streaming the assistant response.
            metadata = ResponseMetadata()

            # Initialize the reference before entering the
            # try block so cleanup remains safe if client
            # initialization itself fails.
            provider = None

            try:

                # Establish an authenticated inference client.
                provider = ChatProvider()

                with st.chat_message("assistant"):

                    # Stream visible assistant text directly
                    # into the conversation interface.
                    #
                    # build_llm_history() supplies complete
                    # conversation-level context, including
                    # the current unresolved user prompt.
                    #
                    # No steering predictions or recommendations
                    # are added to the LLM request.
                    # =====================================================
                    # POC LLM CONTEXT MANAGEMENT
                    # =====================================================
                    #
                    # Bound the context transmitted to the hosted LLM to
                    # support extended conversations within free-tier limits.
                    #
                    # Preserve the complete local conversation and all
                    # analytical history. Only the provider request is reduced.

                    full_history = build_llm_history(state)

                    # Retain up to three preceding user-assistant exchanges
                    # plus the current user prompt.
                    llm_history = full_history[-7:]

                    # Use a conservative byte budget without introducing
                    # an additional tokenizer dependency.
                    #
                    # Remove the oldest complete exchange when necessary.
                    # Never truncate or discard the current user prompt.
                    while (
                            len(llm_history) > 1
                            and sum(
                        len(message["content"].encode("utf-8"))
                        for message in llm_history
                    ) > 6000
                    ):
                        llm_history = llm_history[2:]

                    # Retain lightweight provenance for subsequent QA.
                    latest_turn["llm_context_metadata"] = {
                        "policy": "poc_bounded_context_v1",
                        "total_messages": len(full_history),
                        "transmitted_messages": len(llm_history),
                        "omitted_messages": (
                                len(full_history) - len(llm_history)
                        ),
                        "context_reduced": (
                                len(llm_history) < len(full_history)
                        ),
                        "transmitted_content_bytes": sum(
                            len(message["content"].encode("utf-8"))
                            for message in llm_history
                        ),
                    }

                    response = st.write_stream(
                        provider.stream_response(
                            llm_history,
                            metadata,
                        )
                    )

                # --------------------------------------------
                # Validate the generated response
                # --------------------------------------------

                # The provider should return visible text.
                # Reject empty responses or unexpected return
                # types instead of recording a false completion.
                if not isinstance(response, str) or not response.strip():

                    raise RuntimeError(
                        "The provider returned no assistant text."
                    )

                # Accept normal completion and token-limited
                # completion. Other termination conditions are
                # treated as unresolved generation failures.
                if metadata.finish_reason not in {"stop", "length"}:

                    raise RuntimeError(
                        "The response stream did not complete normally."
                    )

                # --------------------------------------------
                # Persist the completed exchange
                # --------------------------------------------

                # Convert the metadata dataclass to a dictionary
                # and update the existing turn record.
                #
                # Do not append a second turn for the assistant
                # response. The prompt and response belong to
                # the same user-assistant exchange.
                complete_turn(
                    latest_turn,
                    response,
                    asdict(metadata),
                )
                # Preserve successful attempt metadata without
                # copying the generated assistant response.

                record_event(
                    events,
                    state,
                    "response_completed",
                    turn=latest_turn,
                    metadata=asdict(metadata),
                )

            except Exception as exc:

                # --------------------------------------------
                # Handle inference failures
                # --------------------------------------------

                # Preserve the original prompt and turn identity.
                # Present a concise error rather than exposing
                # potentially sensitive provider exception details.

                # Retain the underlying analytical error in backend logs
                # while allowing conversational generation to continue.
                traceback.print_exc()

                #
                # A failed API request is not an analytical
                # indication of user dissatisfaction.
                fail_turn(
                    latest_turn,
                    f"Response unavailable ({type(exc).__name__}). "
                    "Please retry or discard the unresolved turn.",
                )
                # Retain the failure independently of the turn's
                # mutable status and error fields.
                #
                # Capture the HTTP status when supplied by Groq,
                # but never export the raw exception message.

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
                # Release inference resources
                # --------------------------------------------

                # Close the provider client regardless of
                # successful completion or inference failure.
                if provider is not None:
                    provider.close()

            # Refresh the application using the updated
            # completed or failed turn state.
            #
            # This also refreshes the composer, task metrics,
            # and technical diagnostics.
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

                # Return the same exchange to pending status.
                # Preserve the original prompt, turn identifier,
                # task membership, and submission timestamp.
                latest_turn["status"] = "pending"
                latest_turn["error"] = None

                # Record the user's explicit retry action.
                # The next generation attempt will receive
                # a new attempt number.

                record_event(
                    events,
                    state,
                    "response_retried",
                    turn=latest_turn,
                )

                # The next rerun will process the pending turn
                # through the standard inference workflow.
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

    # Display compact guidance directly above the mobile
    # prompt composer.
    #
    # Desktop users already have access to recommendations
    # in the adjacent Companion workspace.
    #
    # Do not record presentation when the Conversation tab
    # is inactive or an assistant response remains unresolved.

    if is_mobile and show_chat and not unresolved:

        try:

            mobile_recommendation = (
                synchronize_recommendations(state)
            )

            render_mobile_guidance(
                mobile_recommendation
            )

        except Exception:

            # Recommendation failure must not interfere
            # with ordinary conversational functionality.

            traceback.print_exc()
    # --------------------------------------------------------
    # 5.5 Prompt composer
    # --------------------------------------------------------

    # Prevent additional submissions while the previous
    # exchange remains unresolved.
    #
    # A stable widget key identifies the composer across
    # ordinary Streamlit reruns.
    prompt = st.chat_input(
        "What would you like to accomplish?",
        disabled=unresolved or is_synthetic,
        key="prompt_composer",
    )

    # Register only nonempty user submissions.
    if prompt and prompt.strip() and not is_synthetic:
        # Register the prompt once and capture its stable identity.
        # The event contains metadata only, not the prompt text.

        submitted_turn = submit_prompt(state, prompt)

        record_event(
            events,
            state,
            "prompt_submitted",
            turn=submitted_turn,
        )


        # Request a fresh script execution so the newly
        # registered pending turn is rendered and processed
        # through the same generation workflow used for retries.
        st.rerun()


# ============================================================
# 6. STEERING COMPANION WORKSPACE
# ============================================================

# Reuse the same analytical interface in both layouts.
#
# Desktop:
#     Fixed-height Companion beside the conversation.
#
# Mobile:
#     Full-width Companion in a dedicated tab.
#
# Only render the mobile Companion when its tab is active.
# This avoids recording exposure to recommendations that
# were never presented in the active workspace.

if show_companion:

    with companion_column:

        if not is_mobile:

            st.subheader("Steering Companion")

        with st.container(
            height=companion_height,
            border=True,
            gap="xsmall",
        ):

            render_steering_companion(
                state,
                qa_enabled=qa_enabled,
            )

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

            # Summarize operational history for the active workspace.
            # Live and synthetic event histories remain independent.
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

                st.metric("Failed attempts", summary["failed_attempts"])
                st.metric("Retries", summary["retries"])
                st.metric("Discarded turns", summary["discarded_turns"])
                st.caption(f"{summary['total_events']} events recorded")

                # Display recent events in reverse chronological order.
                # Retain the complete history for export.
                if events:
                    recent_events = [
                        {
                            "Event": event["event_type"],
                            "Task turn": event["task_position"],
                            "Attempt": event["response_attempt"],
                            "HTTP": event["http_status"],
                        }
                        for event in reversed(events[-20:])
                    ]

                    st.dataframe(
                        recent_events,
                        hide_index=True,
                        width="stretch",
                    )

                # Distinguish synthetic and live operational exports.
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

        # Export captured analytical results on explicit
        # request rather than serializing potentially large
        # recommendation histories during every UI rerun.

        with st.expander("Research Export"):

            st.caption(
                "Export captured analytical measurements, "
                "recommendation decisions and operational "
                "events for the current conversation."
            )

            st.caption(
                f"{state['task_number']} tasks · "
                f"{len(state['turns'])} retained user turns"
            )

            st.caption(
                "Raw prompts and assistant responses are "
                "excluded. Derived measurements and "
                "identifiers may still be sensitive."
            )

            if st.button(
                "Prepare research export",
                key="prepare_research_export",
                width="stretch",
            ):

                try:

                    # Construct a snapshot using the existing
                    # records without executing model inference.

                    export_data = export_research_json(
                        state,
                        events,
                    )

                    export_size = len(
                        export_data.encode("utf-8")
                    )

                    st.caption(
                        f"Export size: "
                        f"{export_size / 1024:.1f} KiB"
                    )

                    st.download_button(
                        "Download research JSON",
                        data=export_data,
                        file_name=(
                            "companion_research_"
                            f"{state['conversation_id'][:8]}.json"
                        ),
                        mime="application/json",
                        key="download_research_export",
                        width="stretch",
                        on_click="ignore",
                    )

                except Exception:

                    # An export failure must not affect
                    # conversational or analytical state.

                    traceback.print_exc()

                    st.error(
                        "Research export could not be prepared. "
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

                    traceback.print_exc()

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