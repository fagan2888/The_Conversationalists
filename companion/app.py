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

# Initialize the first conversation only when no existing
# conversation is present in session state.
if "conversation" not in st.session_state:

    st.session_state.conversation = create_conversation(
        st.session_state.session_id
    )

# Obtain a reference to the persistent conversation dictionary.
# Changes to this object update the conversation retained in
# Streamlit session state.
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

# Display configured model identity directly from application
# configuration rather than relying on the LLM's generated
# description of itself.
st.caption(
    f"Conversational AI powered by {MODEL_DISPLAY_NAME} "
    f"via {LLM_PROVIDER}"
)

# Reserve separate areas for conversation controls and a
# concise summary of the current analytical task.
control_1, control_2, control_3 = st.columns([1, 1, 4])


# ------------------------------------------------------------
# New conversation
# ------------------------------------------------------------

with control_1:

    # A new conversation discards the current in-memory
    # conversational and analytical history.
    #
    # The application session identifier remains unchanged.
    if st.button(
        "New Conversation",
        disabled=busy,
    ):

        st.session_state.conversation = create_conversation(
            st.session_state.session_id
        )

        # Rebuild the interface immediately using the new
        # conversation rather than continuing with stale state.
        st.rerun()


# ------------------------------------------------------------
# New analytical task
# ------------------------------------------------------------

with control_2:

    # A new task preserves the full conversation available to
    # the LLM while establishing a new analytical boundary.
    #
    # Disable this operation while an exchange is unresolved
    # to prevent a response from crossing task boundaries.
    if st.button(
        "Start New Task",
        disabled=unresolved,
    ):

        start_new_task(state)

        # Refresh task-relative metrics and application state.
        st.rerun()


# ------------------------------------------------------------
# Active task summary
# ------------------------------------------------------------

with control_3:

    # Show the current analytical task number and the number
    # of registered user prompts belonging to that task.
    st.caption(
        f"Task {state['task_number']} · "
        f"{len(current_task_turns(state))} user turns"
    )

st.divider()


# ============================================================
# 4. MAIN WORKSPACE LAYOUT
# ============================================================

# Allocate approximately 60% of the workspace to the
# conversational interface and 40% to the Steering Companion.
#
# These proportions are provisional and will be revisited
# during detailed interface design.
chat_column, companion_column = st.columns([3, 2])


# ============================================================
# 5. CONVERSATIONAL WORKSPACE
# ============================================================

with chat_column:

    st.subheader("Conversation")

    # Use a fixed-height scrollable container so that long
    # conversations do not continually push the prompt
    # composer farther down the page.
    transcript = st.container(
        height=550,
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
                    response = st.write_stream(
                        provider.stream_response(
                            build_llm_history(state),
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

            except Exception as exc:

                # --------------------------------------------
                # Handle inference failures
                # --------------------------------------------

                # Preserve the original prompt and turn identity.
                # Present a concise error rather than exposing
                # potentially sensitive provider exception details.
                #
                # A failed API request is not an analytical
                # indication of user dissatisfaction.
                fail_turn(
                    latest_turn,
                    f"Response unavailable ({type(exc).__name__}). "
                    "Please retry or discard the unresolved turn.",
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

                # The next rerun will process the pending turn
                # through the standard inference workflow.
                st.rerun()

        with discard_col:

            if st.button("Discard unresolved turn"):

                # Remove the most recent unresolved exchange.
                # Earlier completed conversation history
                # remains unchanged.
                #
                # Future observability will need to retain a
                # separate record of discarded attempts.
                state["turns"].pop()

                st.rerun()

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
        disabled=unresolved,
        key="prompt_composer",
    )

    # Register only nonempty user submissions.
    if prompt and prompt.strip():

        # Preserve the prompt exactly as submitted.
        # State management assigns the identifiers, timestamps,
        # and conversation-relative and task-relative positions.
        submit_prompt(state, prompt)

        # Request a fresh script execution so the newly
        # registered pending turn is rendered and processed
        # through the same generation workflow used for retries.
        st.rerun()


# ============================================================
# 6. STEERING COMPANION WORKSPACE
# ============================================================

# This panel is deliberately separated from conversational
# response generation.
#
# Future integrations will analyze the current analytical
# task and offer advisory recommendations without altering
# the user's submitted prompt or the underlying LLM request.
with companion_column:

    st.subheader("Steering Companion")

    # Development-stage placeholder. Do not display synthetic
    # steering predictions or fabricated analytical scores.
    st.info(
        "Steering analytics and recommendation guidance "
        "will be integrated here."
    )

    # --------------------------------------------------------
    # 6.1 Task-level summary metrics
    # --------------------------------------------------------

    metric_1, metric_2 = st.columns(2)

    # Display the human-readable current task sequence.
    metric_1.metric(
        "Task",
        state["task_number"],
    )

    # Count registered user turns within the active task.
    # Unlike conversation-level history, this count resets
    # when the user starts a new analytical task.
    metric_2.metric(
        "Task turns",
        len(current_task_turns(state)),
    )

    st.divider()

    # --------------------------------------------------------
    # 6.2 Steering profile
    # --------------------------------------------------------

    # Future integration:
    # Display the cumulative profile of the eight steering
    # tactics and compare task-relative densities against
    # the frozen historical reference benchmarks.
    st.markdown("**Steering Profile**")

    st.caption(
        "Reserved for the eight steering tactics "
        "and historical reference benchmarks."
    )

    st.divider()

    # --------------------------------------------------------
    # 6.3 Steering trajectory
    # --------------------------------------------------------

    # Future integration:
    # Visualize how steering behavior evolves across the
    # successive turns of the current analytical task.
    st.markdown("**Steering Trajectory**")

    st.caption(
        "Reserved for longitudinal steering behavior."
    )

    st.divider()

    # --------------------------------------------------------
    # 6.4 Conversational diagnostics
    # --------------------------------------------------------

    # Future integration:
    # Display Aggravation and supported behavioral patterns
    # using the frozen analytical methodologies developed
    # during the preceding research phases.
    #
    # Technical API failures must remain separate from these
    # behavioral measurements.
    st.markdown("**Conversational Diagnostics**")

    st.caption(
        "Reserved for Aggravation and behavioral patterns."
    )

    st.divider()

    # --------------------------------------------------------
    # 6.5 Adaptive recommendation guidance
    # --------------------------------------------------------

    # Future integration:
    # Present recommendations selected by the operational
    # recommendation engine.
    #
    # Guidance remains advisory. The user retains control
    # over whether to adopt, edit, or dismiss a recommendation.
    st.markdown("**Suggested Next Step**")

    st.caption(
        "Reserved for evidence-informed recommendations."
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