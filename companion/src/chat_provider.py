"""
Hosted conversational LLM inference.

RESPONSIBILITIES
----------------
- Construct bounded conversational requests for Groq.
- Apply request-specific steering augmentation.
- Preserve recent conversational context where possible.
- Stream visible assistant responses to the application.
- Capture inference measurements and exact request provenance.

INVARIANTS
----------
- Never modify the stored conversational transcript.
- Never truncate the current user prompt.
- Keep historical exchanges in chronological order.
- Keep raw request diagnostics separate from scalar metadata.
- Perform no automatic retries or steering inference.
"""

from copy import deepcopy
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
from .contextual_recommendations import bounded_text
from .provider_budget import (
    reserve_provider_request,
    release_provider_request,
)

# ============================================================
# 1. CONTEXT MANAGEMENT CONFIGURATION
# ============================================================

CONTEXT_POLICY = "provider_bounded_context_v3"

# Avoid retaining fragments too small to provide useful context.
MIN_EXCHANGE_BYTES = 384
MIN_USER_CONTEXT_BYTES = 128


# ============================================================
# 2. RESPONSE METADATA
# ============================================================

@dataclass
class ResponseMetadata:
    """
    Scalar operational measurements for one conversational request.

    Raw prompts, responses and system instructions are deliberately
    excluded from this object.
    """

    model: str = LLM_MODEL
    latency_seconds: float | None = None
    time_to_first_token: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None

    # Context management.
    total_history_messages: int | None = None
    transmitted_history_messages: int | None = None
    omitted_history_messages: int | None = None
    truncated_history_messages: int = 0
    transmitted_content_bytes: int | None = None
    context_reduced: bool = False
    context_budget_exceeded: bool = False

    # Request-specific augmentation.
    augmentation_requested: bool = False
    augmentation_acknowledged: bool = False
    augmentation_instruction_bytes: int = 0

    # Response-level steering contract.
    augmentation_contract_version: str | None = None
    augmentation_contract_status: str = "not_requested"
    augmentation_suppression_reason: str | None = None


# ============================================================
# 3. BOUNDED CONVERSATIONAL CONTEXT
# ============================================================

def content_bytes(text: str) -> int:
    """Measure UTF-8 message content size."""
    return len(text.encode("utf-8"))


def build_bounded_history(
    history: list[dict],
    system_instruction: str,
) -> tuple[list[dict], int]:
    """
    Preserve as much useful recent context as the budget permits.

    DATA FLOW
    ---------
    Complete conversation
        -> recent exchange window
        -> newest-first byte allocation
        -> chronologically ordered bounded history.

    Complete exchanges are preferred. If the next exchange
    cannot fit, retain excerpts from both messages when enough
    capacity remains, then stop adding older exchanges.

    The current prompt and system instruction are never truncated.

    Returns
    -------
    tuple
        Bounded message history and number of truncated messages.
    """
    if not history or history[-1]["role"] != "user":
        raise ValueError("Expected a current user prompt.")

    current = deepcopy(history[-1])

    remaining = (
        MAX_CONTEXT_BYTES
        - content_bytes(system_instruction)
        - content_bytes(current["content"])
    )

    if remaining <= 0:
        return [current], 0

    # Restrict the number of earlier exchanges independently
    # of the byte budget.
    max_messages = MAX_CONTEXT_EXCHANGES * 2 + 1
    recent = history[-max_messages:-1]

    retained = []
    truncated_count = 0

    # Allocate available capacity to the newest exchanges first.
    for index in range(len(recent) - 2, -1, -2):
        user_message = recent[index]
        assistant_message = recent[index + 1]

        if (
            user_message["role"] != "user"
            or assistant_message["role"] != "assistant"
        ):
            raise ValueError("Expected complete historical exchanges.")

        user_text = user_message["content"]
        assistant_text = assistant_message["content"]

        user_size = content_bytes(user_text)
        assistant_size = content_bytes(assistant_text)
        exchange_size = user_size + assistant_size

        # Retain complete exchanges whenever possible.
        if exchange_size <= remaining:
            retained.insert(
                0,
                [
                    deepcopy(user_message),
                    deepcopy(assistant_message),
                ],
            )
            remaining -= exchange_size
            continue

        # Do not insert extremely small or uninformative fragments.
        if remaining < MIN_EXCHANGE_BYTES:
            break

        # Reserve a useful portion of the available space for the
        # previous user prompt. Give the remainder to the response.
        user_limit = min(
            user_size,
            max(MIN_USER_CONTEXT_BYTES, remaining // 3),
        )

        assistant_limit = remaining - user_limit

        # Reallocate unused response capacity to the user prompt.
        if assistant_size < assistant_limit:
            user_limit = min(
                user_size,
                remaining - assistant_size,
            )
            assistant_limit = remaining - user_limit

        bounded_user, user_truncated = bounded_text(
            user_text,
            user_limit,
        )
        bounded_assistant, assistant_truncated = bounded_text(
            assistant_text,
            assistant_limit,
        )

        retained.insert(
            0,
            [
                {"role": "user", "content": bounded_user},
                {
                    "role": "assistant",
                    "content": bounded_assistant,
                },
            ],
        )

        truncated_count += int(user_truncated)
        truncated_count += int(assistant_truncated)

        # Older exchanges must not displace the more recent excerpt.
        break

    bounded_history = [
        message
        for exchange in retained
        for message in exchange
    ]

    bounded_history.append(current)

    return bounded_history, truncated_count


# ============================================================
# 4. HOSTED CONVERSATIONAL PROVIDER
# ============================================================

class ChatProvider:
    """
    Manage an independent Groq conversational inference client.

    The exact request parameters remain available separately
    for full diagnostic capture by the application.
    """

    def __init__(self):
        if not LLM_API_KEY:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.client = Groq(
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )

        # Request snapshots must not contain authentication headers
        # or API credentials.
        self.request_snapshot = None
        self.request_acknowledged = False

    def stream_response(
        self,
        history: list[dict],
        metadata: ResponseMetadata,
        *,
        augmentation_instruction: str = "",
    ) -> Iterator[str]:
        """
        Stream visible assistant content and record request metadata.

        Historical context can cross analytical task boundaries.
        Augmentation applies only to this individual request.
        """
        self.request_snapshot = None
        self.request_acknowledged = False

        if not isinstance(augmentation_instruction, str):
            raise TypeError("Expected an augmentation instruction.")

        instruction = augmentation_instruction.strip()

        system_instruction = SYSTEM_PROMPT

        if instruction:
            system_instruction += "\n\n" + instruction

        metadata.augmentation_requested = False
        metadata.augmentation_acknowledged = False
        metadata.augmentation_instruction_bytes = content_bytes(
            instruction
        )

        # --------------------------------------------------------
        # 4.1 Construct bounded request context
        # --------------------------------------------------------

        bounded_history, truncated_count = build_bounded_history(
            history,
            system_instruction,
        )

        metadata.total_history_messages = len(history)

        metadata.transmitted_history_messages = len(
            bounded_history
        )

        metadata.omitted_history_messages = (
            len(history) - len(bounded_history)
        )

        metadata.truncated_history_messages = truncated_count

        metadata.context_reduced = (
            metadata.omitted_history_messages > 0
            or truncated_count > 0
        )

        metadata.transmitted_content_bytes = (
            content_bytes(system_instruction)
            + sum(
                content_bytes(message["content"])
                for message in bounded_history
            )
        )

        # Preserve oversized current prompts rather than silently
        # modifying them. Explicitly record this budget exception.
        metadata.context_budget_exceeded = (
            metadata.transmitted_content_bytes > MAX_CONTEXT_BYTES
        )

        messages = [
            {
                "role": "system",
                "content": system_instruction,
            },
            *bounded_history,
        ]

        # --------------------------------------------------------
        # 4.2 Configure and capture the exact request
        # --------------------------------------------------------

        parameters = {
            "model": LLM_MODEL,
            "messages": messages,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "stream": True,
        }

        reasoning_effort = MODEL_REASONING_EFFORT.get(LLM_MODEL)

        if reasoning_effort is not None:
            parameters["reasoning_effort"] = reasoning_effort

        # Capture application-level request parameters exactly as
        # supplied to the SDK, not reconstructed after generation.
        self.request_snapshot = deepcopy(parameters)

        start = perf_counter()
        stream = None
        acquired = False

        try:
            acquired = reserve_provider_request(
                "chat", messages
            )

            metadata.augmentation_requested = bool(instruction)

            stream = self.client.chat.completions.create(
                **parameters
            )

            # ----------------------------------------------------
            # 4.3 Process streamed response chunks
            # ----------------------------------------------------

            for chunk in stream:
                self.request_acknowledged = True

                if metadata.augmentation_requested:
                    metadata.augmentation_acknowledged = True

                if chunk.model:
                    metadata.model = chunk.model

                usage = getattr(chunk, "usage", None)

                if usage is None:
                    groq_metadata = getattr(chunk, "x_groq", None)
                    usage = getattr(groq_metadata, "usage", None)

                if usage is not None:
                    metadata.prompt_tokens = usage.prompt_tokens
                    metadata.completion_tokens = (
                        usage.completion_tokens
                    )
                    metadata.total_tokens = usage.total_tokens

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
            # Capture elapsed time for successful and failed requests.
            metadata.latency_seconds = perf_counter() - start
            try:
                if stream is not None:
                    stream.close()
            finally:
                release_provider_request(acquired)

    def close(self):
        """Release resources held by the provider client."""
        self.client.close()