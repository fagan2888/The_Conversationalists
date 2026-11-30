
"""
Shared conversation formatting and tokenization for ModernBERT classifiers.

Converts prepared conversation histories into role-tagged text, then
tokenizes them within a specified budget. Preserves the current user
prompt and as many recent, complete historical exchanges as possible.

Used by both frozen-encoder and fine-tuned ModernBERT classifiers.
"""

ROLE_MARKERS = {"user": "User", "assistant": "Assistant"}
MESSAGE_SEPARATOR = "\n\n"

def normalize_message_content(content) -> str:
    """
    Convert missing message content to empty text.

    Preserve existing strings unchanged. Treat None and floating-point
    NaN as missing, while rejecting unsupported non-string content.

    Args:
        content: Raw user or assistant message content.

    Returns:
        Original string, or an empty string for missing content.

    Raises:
        ValueError: If content is neither a string nor recognized null.
    """
    if content is None:
        return ""

    if isinstance(content, float) and content != content:
        return ""

    if not isinstance(content, str):
        raise ValueError(
            f"Unsupported message content type: {type(content).__name__}"
        )

    return content

def serialize_messages(messages: list[dict]) -> str:
    """
    Combine structured conversation messages into a single role-tagged string.

    Prefix each message with "User:" or "Assistant:" and separate messages
    with blank lines, preserving their original order. Validate the message
    roles and contents, and require the conversation to end with a user prompt.

    Args:
        messages: Ordered dictionaries containing "role" and "content",
            including preceding exchanges and the current user prompt.

    Returns:
        A single text string ready for ModernBERT tokenization.

    Raises:
        ValueError: If messages are missing, have invalid roles or contents,
            or do not end with a user message.
    """
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("The final message must be the current user prompt.")

    serialized_messages = []

    for message in messages:
        role = message["role"]

        if role not in ROLE_MARKERS:
            raise ValueError(f"Invalid message role: {role!r}")

        content = normalize_message_content(message["content"])

        serialized_messages.append(f"{ROLE_MARKERS[role]}: {content}")

    return MESSAGE_SEPARATOR.join(serialized_messages)


def encode_context_with_budget(
    messages: list[dict],
    max_tokens: int,
    tokenizer
) -> dict:
    """
    Tokenize a conversation while preserving the current user prompt first.

    If the full conversation fits, retain every message. Otherwise, start
    with the current prompt and add complete historical user/assistant
    exchanges from newest to oldest. Stop when the next exchange does not
    fit, keeping the selected messages in chronological order.

    Tokenize each candidate conversation in full to account for role
    markers, message separators, and ModernBERT's special tokens.

    If the current prompt exceeds the budget by itself, discard the history
    and keep the "User:" marker plus the final portion of the prompt.

    Args:
        messages: Ordered dictionaries containing zero or more complete
            user/assistant exchanges followed by the current user prompt.
        max_tokens: Maximum sequence length, including special tokens.
        tokenizer: Pretrained ModernBERT tokenizer.

    Returns:
        Dictionary containing:
        - input_ids: Token IDs for the retained conversation.
        - attention_mask: Ones for every token; no padding is applied.
        - token_count: Final sequence length.
        - n_prior_exchanges_kept: Number of complete exchanges retained.
        - n_prior_exchanges_total: Total available preceding exchanges.
        - prompt_truncated: Whether the current prompt required truncation.

    Raises:
        ValueError: If the budget is invalid, the conversation structure
            is invalid, or the budget cannot accommodate the user prefix.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")

    # Normalize missing user and assistant content before any
    # serialization, tokenization, or prompt-truncation logic.
    # Preserve roles and message order without modifying source records.
    messages = [
        {
            **message,
            "content": normalize_message_content(message["content"])
        }
        for message in messages
    ]

    # Historical messages must alternate user/assistant, ending in
    # the current user prompt.
    expected_roles = [
        "user" if i % 2 == 0 else "assistant"
        for i in range(len(messages))
    ]

    if not messages or [m["role"] for m in messages] != expected_roles:
        raise ValueError(
            "Expected complete user/assistant exchanges ending with a user prompt."
        )

    serialize_messages(messages)  # Validate roles and message contents.

    current_message = messages[-1]
    history = messages[:-1]
    n_prior_exchanges = len(history) // 2

    def encode_messages(selected_messages: list[dict]) -> list[int]:
        """
        Serialize and tokenize selected conversation messages.

        Args:
            selected_messages: Ordered user/assistant messages to encode.

        Returns:
            Token IDs including special tokens, without padding or truncation.
        """
        return tokenizer(
            serialize_messages(selected_messages),
            add_special_tokens=True,
            truncation=False,
            padding=False
        )["input_ids"]

    # Start with the current prompt alone.
    prompt_ids = encode_messages([current_message])
    prompt_truncated = len(prompt_ids) > max_tokens

    if prompt_truncated:
        # Oversized prompt: retain its role prefix and recent content.
        prefix_ids = tokenizer.encode(
            "User: ", add_special_tokens=False
        )
        content_ids = tokenizer.encode(
            current_message["content"], add_special_tokens=False
        )
        special_count = tokenizer.num_special_tokens_to_add(pair=False)

        # Calculate the number of content tokens we can retain.
        # Reserve space for the role prefix and ModernBERT's special tokens.
        remaining = max_tokens - len(prefix_ids) - special_count

        if remaining < 1:
            raise ValueError(
                "Token budget is too small to preserve the user role."
            )

        # Assemble the [CLS] ... [SEP] sequence explicitly.
        # This supports the TokenizersBackend used in our environment.
        input_ids = (
            [tokenizer.cls_token_id]
            + prefix_ids
            + content_ids[-remaining:]
            + [tokenizer.sep_token_id]
        )
        n_kept = 0

    else:
        # Current prompt fits: try adding complete preceding exchanges.
        kept_history = []
        input_ids = prompt_ids

        for offset in range(len(history) - 2, -1, -2):
            exchange = history[offset:offset + 2]

            # Construct the candidate conversation.
            # Prepend this historical exchange to the exchanges already
            # retained, then append the current user prompt.
            candidate = exchange + kept_history + [current_message]

            # Tokenize the complete candidate to measure its actual length.
            candidate_ids = encode_messages(candidate)

            # Decide whether to retain this historical exchange.
            # If the candidate fits, update both kept_history and input_ids.
            # Otherwise, stop: we preserve a continuous recent history.
            if len(candidate_ids) <= max_tokens:
                kept_history = exchange + kept_history
                input_ids = candidate_ids
            else:
                break

        n_kept = len(kept_history) // 2

    assert len(input_ids) <= max_tokens

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "token_count": len(input_ids),
        "n_prior_exchanges_kept": n_kept,
        "n_prior_exchanges_total": n_prior_exchanges,
        "prompt_truncated": prompt_truncated,
    }


def prepare_modernbert_input(
    record,
    context_store,
    tokenizer,
    max_tokens: int
) -> dict:
    """
    Retrieve and tokenize a modeling turn using the shared context rules.

    Args:
        record: Modeling record containing episode_id and turn_id.
        context_store: Initialized EpisodeContextStore holding the
            prepared conversation histories.
        tokenizer: Pretrained ModernBERT tokenizer.
        max_tokens: Maximum sequence length, including special tokens.

    Returns:
        Dictionary containing episode_id, turn_id, model input IDs,
        attention mask, and historical-context truncation diagnostics.
    """
    episode_id = int(record["episode_id"])
    turn_id = int(record["turn_id"])

    context = context_store.build(episode_id, turn_id)

    encoded = encode_context_with_budget(
        context["messages"],
        max_tokens,
        tokenizer
    )

    # Verify that encoding used the correct retrieved conversation.
    assert encoded["n_prior_exchanges_total"] == context["n_prior_exchanges"]

    return {
        "episode_id": episode_id,
        "turn_id": turn_id,
        **encoded,
    }
