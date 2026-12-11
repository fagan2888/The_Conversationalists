"""
Hosted conversational LLM inference.

HIGH-LEVEL OVERVIEW
-------------------
Construct bounded conversational requests, optionally incorporate
temporary steering augmentation, stream visible assistant content,
and capture provider-reported technical metadata.

DATA FLOW
---------
Original conversation history + optional augmentation instruction
    -> construct request-specific system instruction
    -> apply conversational context budget
    -> stream hosted LLM response
    -> capture operational and augmentation metadata.

ARCHITECTURAL RESPONSIBILITIES
------------------------------
- Manage authenticated Groq inference connections.
- Construct provider-specific conversational requests.
- Support optional, request-scoped steering augmentation.
- Preserve original user prompts and conversational history.
- Capture response timing, token usage and completion metadata.
- Release network resources after inference.

INVARIANTS
----------
- No Streamlit dependency.
- No steering classification or recommendation selection.
- No modification of stored conversation messages.
- No persistent accumulation of augmentation instructions.
- No additional API request for steering augmentation.
- No interpretation of transmitted guidance as user adoption.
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
# 1. RESPONSE METADATA
# ============================================================

@dataclass
class ResponseMetadata:
    """
    Technical metadata collected during one response attempt.

    Timing values are measured in seconds. Token counts reflect
    provider-reported usage rather than local estimates.

    Augmentation metadata distinguishes request initiation from
    receipt of a provider response. Neither establishes that
    the assistant followed the guidance.
    """

    model: str = LLM_MODEL

    # Response timing.
    latency_seconds: float | None = None
    time_to_first_token: float | None = None

    # Provider-reported token consumption.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    # Provider-reported termination condition.
    finish_reason: str | None = None

    # Conversational context-management diagnostics.
    total_history_messages: int | None = None
    transmitted_history_messages: int | None = None
    omitted_history_messages: int | None = None
    transmitted_content_bytes: int | None = None
    context_reduced: bool = False

    # Request-scoped augmentation diagnostics.
    augmentation_requested: bool = False
    augmentation_acknowledged: bool = False
    augmentation_instruction_bytes: int = 0


# ============================================================
# 2. HOSTED LLM PROVIDER
# ============================================================

class ChatProvider:
    """
    Interface between the application and Groq-hosted LLMs.

    Recommendation selection and augmentation assembly occur
    outside this class. The provider receives only the final,
    application-controlled augmentation instruction.
    """

    def __init__(self):
        """
        Initialize an authenticated inference client.

        Automatic retries remain disabled because the application
        manages response recovery explicitly.
        """
        if not LLM_API_KEY:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.client = Groq(
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )

    # ========================================================
    # 2.1 STREAM CONVERSATIONAL RESPONSE
    # ========================================================

    def stream_response(
        self,
        history: list[dict],
        metadata: ResponseMetadata,
        *,
        augmentation_instruction: str = "",
    ) -> Iterator[str]:
        """
        Generate and stream one conversational LLM response.

        Parameters
        ----------
        history
            Chronologically ordered original conversation messages,
            including the current unresolved user prompt.

        metadata
            Mutable response-attempt metadata populated during
            request construction and provider streaming.

        augmentation_instruction
            Optional, application-controlled instruction assembled
            from the recommendations captured at prompt submission.

            The instruction applies only to this response request.
            An empty instruction preserves ordinary chat behavior.

        Yields
        ------
        str
            Incremental fragments of visible assistant text.
        """

        # ----------------------------------------------------
        # 2.1.1 Construct request-specific system instruction
        # ----------------------------------------------------

        if not isinstance(augmentation_instruction, str):
            raise TypeError(
                "Augmentation instruction must be a string."
            )

        augmentation_instruction = augmentation_instruction.strip()

        # Construct a new local string for every request.
        # The configured SYSTEM_PROMPT is never modified.
        system_instruction = SYSTEM_PROMPT

        if augmentation_instruction:
            system_instruction = (
                f"{SYSTEM_PROMPT}\n\n"
                f"{augmentation_instruction}"
            )

        # Reset request-specific augmentation metadata.
        metadata.augmentation_requested = False
        metadata.augmentation_acknowledged = False

        metadata.augmentation_instruction_bytes = len(
            augmentation_instruction.encode("utf-8")
        )

        # ----------------------------------------------------
        # 2.1.2 Construct bounded conversational context
        # ----------------------------------------------------

        # Restrict only the context supplied to the provider.
        # The stored transcript and analytical history remain intact.
        max_messages = (MAX_CONTEXT_EXCHANGES * 2) + 1

        bounded_history = history[-max_messages:]

        # Include the complete request-specific system instruction
        # in the existing content-byte budget.
        system_bytes = len(
            system_instruction.encode("utf-8")
        )

        def context_bytes():
            """Measure request message-content bytes."""
            return system_bytes + sum(
                len(message["content"].encode("utf-8"))
                for message in bounded_history
            )

        # Remove oldest complete exchanges when necessary.
        # Never truncate or discard the current user prompt.
        while (
            len(bounded_history) > 1
            and context_bytes() > MAX_CONTEXT_BYTES
        ):
            bounded_history = bounded_history[2:]

        # Capture the actual provider context-management result.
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

        # Preserve the original role/content history structure.
        # Augmentation exists only inside this request's system message.
        messages = [
            {
                "role": "system",
                "content": system_instruction,
            },
            *bounded_history,
        ]

        # ----------------------------------------------------
        # 2.1.3 Configure inference request
        # ----------------------------------------------------

        parameters = {
            "model": LLM_MODEL,
            "messages": messages,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "stream": True,
        }

        # Reasoning controls differ across model families.
        reasoning_effort = MODEL_REASONING_EFFORT.get(LLM_MODEL)

        if reasoning_effort is not None:
            parameters["reasoning_effort"] = reasoning_effort

        # ----------------------------------------------------
        # 2.1.4 Initiate inference
        # ----------------------------------------------------

        start = perf_counter()
        stream = None

        try:
            # This records initiation of an augmented request,
            # not confirmation of successful provider processing.
            metadata.augmentation_requested = bool(
                augmentation_instruction
            )

            stream = self.client.chat.completions.create(
                **parameters
            )

            # ------------------------------------------------
            # 2.1.5 Process incremental response chunks
            # ------------------------------------------------

            for chunk in stream:

                # Receipt of a provider chunk confirms that the
                # augmented request received a streaming response.
                # It does not prove compliance with the instruction.
                if metadata.augmentation_requested:
                    metadata.augmentation_acknowledged = True

                if chunk.model:
                    metadata.model = chunk.model

                # --------------------------------------------
                # Extract token usage
                # --------------------------------------------

                usage = getattr(chunk, "usage", None)

                if usage is None:
                    groq_metadata = getattr(
                        chunk,
                        "x_groq",
                        None,
                    )

                    usage = getattr(
                        groq_metadata,
                        "usage",
                        None,
                    )

                # Preserve missing provider metadata as None.
                if usage is not None:
                    metadata.prompt_tokens = usage.prompt_tokens
                    metadata.completion_tokens = usage.completion_tokens
                    metadata.total_tokens = usage.total_tokens

                # --------------------------------------------
                # Extract visible assistant content
                # --------------------------------------------

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                if choice.finish_reason is not None:
                    metadata.finish_reason = choice.finish_reason

                text = choice.delta.content

                if text:
                    if metadata.time_to_first_token is None:
                        metadata.time_to_first_token = (
                            perf_counter() - start
                        )

                    yield text

        finally:
            # ------------------------------------------------
            # 2.1.6 Finalize timing and release stream
            # ------------------------------------------------

            metadata.latency_seconds = perf_counter() - start

            if stream is not None:
                stream.close()

    # ========================================================
    # 2.2 RELEASE PROVIDER RESOURCES
    # ========================================================

    def close(self):
        """Release resources held by the authenticated client."""
        self.client.close()