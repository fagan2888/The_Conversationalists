"""
Conversation, task, and turn lifecycle management.

Responsibilities
----------------
- Create unique identifiers for sessions, conversations, tasks,
  and user-assistant exchanges.
- Maintain chronological conversation history.
- Establish and manage analytical task boundaries.
- Track the lifecycle of submitted user prompts.
- Construct message histories for conversational LLM inference.
- Record response content, timestamps, and technical metadata.

Context Management
------------------
The conversational LLM retains conversation-level context.

The Steering Companion analyzes task-level context.

Starting a new task therefore resets the analytical window without
discarding the existing conversation history available to the LLM.

Starting a new conversation creates an entirely new conversation
and analytical task.

Architecture
------------
This module contains state-management logic only. It does not
depend on Streamlit, the Groq API, or the steering classifiers.

The same functions can therefore be exercised independently
through automated tests.

State is currently maintained in memory by the calling application.
Persistent storage and research event logging are separate concerns.
"""

from datetime import datetime, timezone
from uuid import uuid4


# ============================================================
# Shared identifier and timestamp utilities
# ============================================================

def new_id() -> str:
    """
    Generate a unique identifier using UUID version 4.

    Returns
    -------
    str
        Randomly generated UUID represented as a string.

    Notes
    -----
    Identifiers are independent of conversation positions.
    This allows records to retain stable identities even when
    task boundaries change or an unresolved turn is discarded.
    """

    return str(uuid4())


def utc_now() -> str:
    """
    Generate a timezone-aware UTC timestamp.

    Returns
    -------
    str
        Current UTC timestamp in ISO 8601 format.

    Notes
    -----
    UTC provides a consistent temporal reference across local
    development, cloud deployment, and future analytical logs.

    Wall-clock timestamps are used for event chronology.
    Elapsed inference durations are measured separately by the
    LLM provider using a monotonic performance clock.
    """

    return datetime.now(timezone.utc).isoformat()


# ============================================================
# Conversation initialization
# ============================================================

def create_conversation(session_id: str) -> dict:
    """
    Initialize a new conversation and its first analytical task.

    Parameters
    ----------
    session_id : str
        Identifier of the application session that owns the
        conversation.

    Returns
    -------
    dict
        Newly initialized conversation state.

    Notes
    -----
    A session can contain multiple successive conversations.
    Each conversation begins with its own first analytical task
    and an empty sequence of user-assistant exchanges.
    """

    return {

        # Preserve the application session identifier when
        # creating successive conversations within a session.
        "session_id": session_id,

        # Assign independent identities to the conversation
        # and its initial analytical task.
        "conversation_id": new_id(),
        "task_id": new_id(),

        # Human-readable task sequence within the conversation.
        "task_number": 1,

        # Record when the conversation was initialized.
        "created_at": utc_now(),

        # Chronologically ordered user-assistant exchanges.
        # Includes both current and previous analytical tasks.
        "turns": [],
    }


# ============================================================
# Analytical task management
# ============================================================

def start_new_task(state: dict) -> None:
    """
    Begin a new analytical task within an existing conversation.

    Parameters
    ----------
    state : dict
        Existing conversation state, modified in place.

    Raises
    ------
    RuntimeError
        If the most recent user prompt has not been resolved.

    Notes
    -----
    This operation changes the active task identifier without
    removing any previous user or assistant messages.

    Subsequent task-relative features and steering measurements
    can therefore restart from a new analytical boundary while
    the conversational LLM retains earlier context.

    The task boundary is explicitly initiated by the user.
    Automatic task segmentation is not implemented here.
    """

    # Prevent an incomplete exchange from straddling two
    # analytical tasks.
    if state["turns"] and state["turns"][-1]["status"] != "complete":
        raise RuntimeError("Resolve the pending turn first.")

    # Establish a new analytical identity.
    # Previous turns retain their original task identifiers.
    state["task_id"] = new_id()

    # Advance the human-readable task sequence.
    state["task_number"] += 1


def current_task_turns(state: dict) -> list[dict]:
    """
    Retrieve exchanges belonging to the current analytical task.

    Parameters
    ----------
    state : dict
        Conversation state containing the active task identifier
        and chronological conversation history.

    Returns
    -------
    list[dict]
        Exchanges belonging to the current task, in their
        original chronological order.

    Notes
    -----
    This function does not filter exchanges by completion status.

    The result can therefore include a current pending, generating,
    or failed turn. Downstream analytical components must apply
    the eligibility rules appropriate to their calculations.

    Future steering density, sequence, and Aggravation calculations
    will use task-relative history rather than the complete
    conversation history.
    """

    # Filter using the stable task identifier rather than
    # relying on conversation position or message content.
    return [
        turn
        for turn in state["turns"]
        if turn["task_id"] == state["task_id"]
    ]


# ============================================================
# User prompt submission
# ============================================================

def submit_prompt(state: dict, prompt: str) -> dict:
    """
    Register a newly submitted user prompt.

    Parameters
    ----------
    state : dict
        Conversation state, modified in place.

    prompt : str
        Original user-submitted message.

    Returns
    -------
    dict
        Newly created turn record.

    Raises
    ------
    ValueError
        If the prompt is empty or contains only whitespace.

    RuntimeError
        If a previous turn remains unresolved.

    Notes
    -----
    The user prompt is preserved exactly as submitted. Whitespace
    stripping is used only for validation, not text transformation.

    This is important for behavioral features that depend on the
    original character counts, formatting, and textual content.

    Each turn receives both a conversation-relative position and
    a task-relative position.
    """

    # --------------------------------------------------------
    # Validate the submitted prompt
    # --------------------------------------------------------

    # Reject empty submissions without modifying valid input.
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    # Allow only one unresolved exchange at a time.
    # This protects chronological ordering and reduces the risk
    # of duplicate or overlapping inference requests.
    if state["turns"] and state["turns"][-1]["status"] != "complete":
        raise RuntimeError("An unresolved turn already exists.")

    # --------------------------------------------------------
    # Initialize the turn record
    # --------------------------------------------------------

    turn = {

        # Stable identity for this user-assistant exchange.
        "turn_id": new_id(),

        # Associate the exchange with its parent conversation
        # and current analytical task.
        "conversation_id": state["conversation_id"],
        "task_id": state["task_id"],

        # Position within the complete conversation.
        # Does not reset when starting a new task.
        "conversation_position": len(state["turns"]) + 1,

        # Position within the current analytical task.
        # Restarts at 1 when the task identifier changes.
        "task_position": len(current_task_turns(state)) + 1,

        # Preserve the original prompt and submission timestamp.
        "user_prompt": prompt,
        "user_submitted_at": utc_now(),

        # These fields remain unavailable until a successful
        # assistant response has been received.
        "assistant_response": None,
        "assistant_completed_at": None,
        "response_metadata": None,

        # A pending turn has been submitted but has not yet
        # completed assistant response generation.
        "status": "pending",

        # Error information is populated only if generation fails.
        "error": None,
    }

    # Append the record once, before requesting an LLM response.
    # The same record is updated when generation completes.
    state["turns"].append(turn)

    return turn


# ============================================================
# LLM conversation history
# ============================================================

def build_llm_history(state: dict) -> list[dict]:
    """
    Construct the message history supplied to the conversational LLM.

    Parameters
    ----------
    state : dict
        Conversation state containing chronological exchanges.

    Returns
    -------
    list[dict]
        Ordered messages in role/content format, suitable for
        the hosted conversational LLM API.

    Notes
    -----
    The LLM receives conversation-level history, not merely the
    exchanges belonging to the current analytical task.

    Completed exchanges contribute both their user prompt and
    assistant response.

    The current unresolved exchange contributes its user prompt
    but no assistant response.

    System instructions are added separately by the LLM provider.
    Steering analytics and recommendations are not injected into
    this history.
    """

    messages = []

    # Preserve the chronological order of all exchanges,
    # including exchanges from earlier analytical tasks.
    for turn in state["turns"]:

        # Every registered exchange begins with a user message.
        messages.append({
            "role": "user",
            "content": turn["user_prompt"],
        })

        # Only successfully completed assistant responses become
        # part of subsequent conversational context.
        #
        # Failed or partial responses are not included.
        if turn["status"] == "complete":

            messages.append({
                "role": "assistant",
                "content": turn["assistant_response"],
            })

    return messages


# ============================================================
# Turn completion and failure handling
# ============================================================

def complete_turn(
    turn: dict,
    response: str,
    metadata: dict,
) -> None:
    """
    Finalize an exchange after successful assistant generation.

    Parameters
    ----------
    turn : dict
        Existing turn record, modified in place.

    response : str
        Complete visible assistant response.

    metadata : dict
        Technical inference metadata, including timing, token
        consumption, model identity, and finish reason.

    Notes
    -----
    The original user prompt, submission timestamp, turn identity,
    and task membership remain unchanged.

    This function records the assistant response completion time.
    It does not independently validate the content or determine
    whether the response was satisfactory.
    """

    # Store the completed assistant response for future
    # conversation history and behavioral feature extraction.
    turn["assistant_response"] = response

    # Record when response processing successfully completed.
    turn["assistant_completed_at"] = utc_now()

    # Preserve technical inference measurements separately
    # from the conversational response itself.
    turn["response_metadata"] = metadata

    # Mark the exchange as resolved so that the application
    # can accept the next user prompt.
    turn["status"] = "complete"

    # Clear any previous error associated with a retried turn.
    turn["error"] = None


def fail_turn(turn: dict, error: str) -> None:
    """
    Mark an exchange as unresolved following an inference failure.

    Parameters
    ----------
    turn : dict
        Existing turn record, modified in place.

    error : str
        User-safe description of the failure.

    Notes
    -----
    A failed exchange remains in conversation state so the user
    can retry generation or explicitly discard the exchange.

    Retrying can reuse the same turn identifier and original
    prompt rather than creating another user submission.

    A technical inference failure must not be interpreted as
    user dissatisfaction, an absence of steering behavior, or
    a successful assistant response.
    """

    # Preserve the unresolved exchange for explicit recovery.
    turn["status"] = "failed"

    # Store an error description for presentation by the UI.
    turn["error"] = error