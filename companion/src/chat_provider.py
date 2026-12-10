"""
Hosted conversational LLM inference.

Responsibilities
----------------
- Establish and manage connections to the Groq API.
- Construct conversational requests using the configured LLM.
- Stream assistant responses incrementally to the application.
- Capture response timing, token usage, and completion metadata.
- Release network resources after inference.

Architecture
------------
This module is independent of Streamlit and steering analytics.
It provides a reusable inference interface that can be called from
the application, automated tests, or future evaluation workflows.

The conversational LLM does not receive steering predictions,
diagnostic scores, or recommendation guidance from the Companion.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import Iterator

from groq import Groq

from .config import (
    LLM_API_KEY,
    LLM_MODEL,
    LLM_TIMEOUT,
    MAX_COMPLETION_TOKENS,
    MAX_CONTEXT_EXCHANGES,
    MAX_CONTEXT_BYTES,
    MODEL_REASONING_EFFORT,
    SYSTEM_PROMPT,
)


# ============================================================
# Response metadata
# ============================================================

@dataclass
class ResponseMetadata:
    """
    Technical metadata collected during a single LLM request.

    This mutable object is populated incrementally as response
    chunks arrive from the provider. Keeping metadata separate
    from response text allows the application to stream content
    while retaining information for subsequent diagnostics.

    Timing values are measured in seconds. Token counts reflect
    provider-reported usage rather than local estimates.

    Missing values remain None instead of being interpreted as
    zero, which could otherwise distort performance analysis.
    """

    # Model identifier reported by the inference provider.
    model: str = LLM_MODEL

    # Total elapsed time from request initiation to stream closure.
    latency_seconds: float | None = None

    # Elapsed time until the first visible response text arrives.
    # This excludes reasoning-only chunks without visible content.
    time_to_first_token: float | None = None

    # Provider-reported token consumption.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    # Provider-reported reason for terminating generation.
    # For example, "stop" or "length".
    finish_reason: str | None = None
    # POC context-management diagnostics.
    # Preserve the distinction between stored conversation
    # history and the context transmitted to the hosted LLM.
    total_history_messages: int | None = None
    transmitted_history_messages: int | None = None
    omitted_history_messages: int | None = None
    transmitted_content_bytes: int | None = None
    context_reduced: bool = False

# ============================================================
# Hosted LLM provider
# ============================================================

class ChatProvider:
    """
    Interface between the application and Groq-hosted LLMs.

    Encapsulates provider-specific request construction, streaming,
    authentication, and metadata extraction.

    Keeping these operations in a dedicated class prevents the
    Streamlit interface from becoming dependent on the details of
    the Groq API.

    Future provider integrations can implement a comparable
    interface without changing conversation state management or
    the Companion's analytical components.
    """

    def __init__(self):
        """
        Initialize an authenticated Groq API client.

        Raises
        ------
        ValueError
            If the API key has not been configured.

        Notes
        -----
        Automatic retries are disabled because the application
        manages response recovery explicitly. This avoids hidden
        repeat requests and makes inference attempts easier to
        observe and account for.
        """

        # Validate configuration before attempting network access.
        if not LLM_API_KEY:
            raise ValueError("GROQ_API_KEY is not configured.")

        # Create the client using centrally managed configuration.
        # The API key is obtained from the environment, not stored
        # directly in application source code.
        self.client = Groq(
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )

    def stream_response(
        self,
        history: list[dict],
        metadata: ResponseMetadata,
    ) -> Iterator[str]:
        """
        Generate and stream a conversational LLM response.

        Parameters
        ----------
        history : list[dict]
            Chronologically ordered conversation messages using
            the provider's role/content message structure.

            Includes previous completed exchanges and the current
            user prompt awaiting an assistant response.

        metadata : ResponseMetadata
            Mutable object updated throughout response generation
            with timing, token usage, model identity, and the
            completion status reported by the provider.

        Yields
        ------
        str
            Incremental fragments of visible assistant text.

        Notes
        -----
        The complete conversation history is supplied to the LLM,
        including exchanges belonging to earlier analytical tasks.

        Task boundaries affect the Companion's steering analysis,
        not the conversational context available to the LLM.

        Only visible assistant content is yielded. Reasoning-only
        chunks are not included in the conversation transcript.
        """

        # ----------------------------------------------------
        # Construct bounded POC conversational context
        # ----------------------------------------------------

        # Restrict only the context transmitted to Groq.
        # The complete stored conversation remains available
        # to the transcript and all analytical services.

        max_messages = (MAX_CONTEXT_EXCHANGES * 2) + 1

        bounded_history = history[-max_messages:]

        system_bytes = len(SYSTEM_PROMPT.encode("utf-8"))

        def context_bytes():
            """Estimate request content size conservatively."""
            return system_bytes + sum(
                len(message["content"].encode("utf-8"))
                for message in bounded_history
            )

        # Remove oldest complete exchanges until the context
        # fits within the configured POC content budget.
        #
        # Always preserve the current user prompt.

        while (
                len(bounded_history) > 1
                and context_bytes() > MAX_CONTEXT_BYTES
        ):
            bounded_history = bounded_history[2:]

        # Capture context-management provenance for QA.

        metadata.total_history_messages = len(history)

        metadata.transmitted_history_messages = len(
            bounded_history
        )

        metadata.omitted_history_messages = (
                len(history) - len(bounded_history)
        )

        metadata.context_reduced = (
                metadata.omitted_history_messages > 0
        )

        metadata.transmitted_content_bytes = context_bytes()

        # Preserve the existing system instruction and
        # transmit the bounded conversational history.

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            *bounded_history,
        ]

        # ----------------------------------------------------
        # Configure inference request
        # ----------------------------------------------------

        # Streaming allows the user to begin reading the response
        # before the provider finishes generating the entire text.
        #
        # The completion-token limit constrains response length
        # and helps manage consumption of the free API allowance.
        parameters = {
            "model": LLM_MODEL,
            "messages": messages,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "stream": True,
        }

        # Reasoning controls differ across model families.
        # Only include this parameter when a setting has been
        # explicitly configured for the selected model.
        reasoning_effort = MODEL_REASONING_EFFORT.get(LLM_MODEL)

        if reasoning_effort is not None:
            parameters["reasoning_effort"] = reasoning_effort

        # ----------------------------------------------------
        # Initiate inference
        # ----------------------------------------------------

        # Use a monotonic performance clock for elapsed-time
        # measurements rather than wall-clock timestamps.
        start = perf_counter()

        # Open the streaming connection to the inference provider.
        stream = self.client.chat.completions.create(
            **parameters
        )

        try:

            # ------------------------------------------------
            # Process incremental response chunks
            # ------------------------------------------------

            for chunk in stream:

                # Capture the model identifier returned by the API.
                # This is more reliable for application diagnostics
                # than asking the LLM to identify itself in text.
                if chunk.model:
                    metadata.model = chunk.model

                # --------------------------------------------
                # Extract token usage
                # --------------------------------------------

                # Usage information may be delivered separately
                # from ordinary text chunks.
                usage = getattr(chunk, "usage", None)

                # Some Groq responses expose usage information
                # through provider-specific response metadata.
                # Check that location when standard usage is absent.
                if usage is None:
                    groq_metadata = getattr(chunk, "x_groq", None)
                    usage = getattr(groq_metadata, "usage", None)

                # Retain provider-reported values when available.
                # Do not fabricate counts for missing metadata.
                if usage is not None:
                    metadata.prompt_tokens = usage.prompt_tokens
                    metadata.completion_tokens = usage.completion_tokens
                    metadata.total_tokens = usage.total_tokens

                # --------------------------------------------
                # Extract response content
                # --------------------------------------------

                # Metadata-only chunks may contain no response
                # choices. Skip content extraction in that case.
                if not chunk.choices:
                    continue

                # The application requests one response, so only
                # the first returned choice needs to be processed.
                choice = chunk.choices[0]

                # Record why the provider ended generation.
                # The application uses this to distinguish normal
                # completion from interrupted or truncated output.
                if choice.finish_reason is not None:
                    metadata.finish_reason = choice.finish_reason

                # Extract visible assistant text rather than
                # model-generated reasoning or other metadata.
                text = choice.delta.content

                if text:

                    # Measure latency until the first visible text.
                    # Set this only once, not on every subsequent
                    # response fragment.
                    if metadata.time_to_first_token is None:
                        metadata.time_to_first_token = (
                            perf_counter() - start
                        )

                    # Return the fragment immediately to the caller.
                    # Streamlit consumes these fragments through
                    # st.write_stream() to render the live response.
                    yield text

        finally:

            # ------------------------------------------------
            # Finalize timing and release the response stream
            # ------------------------------------------------

            # The finally block executes after normal iteration
            # or an exception raised while consuming the stream.
            metadata.latency_seconds = perf_counter() - start

            # Release the streaming connection and associated
            # network resources.
            stream.close()

    def close(self):
        """
        Release resources held by the underlying Groq API client.

        Called by the application after response generation,
        including when inference fails.
        """

        self.client.close()