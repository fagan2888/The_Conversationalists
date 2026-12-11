"""
Validate the first-line steering decision while preserving answer streaming.

Only recognized suppression declarations are hidden. Invitations remain
model-authored text. Raw provider output is retained separately for full
request diagnostics; no additional inference or automatic retry occurs.
"""

STEERING_RESPONSE_CONTRACT_VERSION = "1.0.0"

INVITATION_PREFIX = "Steering suggestion:"
SUPPRESSION_PREFIX = "Steering suppressed:"

SUPPRESSION_REASONS = frozenset({
    "already_satisfied",
    "irrelevant",
    "user_declined",
    "unsafe_or_urgent",
})

MAX_HEADER_CHARS = 512


# ============================================================
# 1. RESPONSE CONTRACT VALIDATION
# ============================================================

def parse_steering_header(line):
    """Return a recognized decision and an optional safe reason code."""
    line = line.strip()

    if len(line) > MAX_HEADER_CHARS:
        return "invalid", None

    if line.startswith(INVITATION_PREFIX):
        if line[len(INVITATION_PREFIX):].strip():
            return "invited", None

    if line.startswith(SUPPRESSION_PREFIX):
        reason = line[len(SUPPRESSION_PREFIX):].strip()

        if reason in SUPPRESSION_REASONS:
            return "suppressed", reason

    return "invalid", None


# ============================================================
# 2. STREAMING RESPONSE ADAPTER
# ============================================================

def stream_steering_response(chunks, metadata, raw_chunks):
    """
    Validate one control line without buffering the full answer.

    The caller applies this adapter only to augmented requests.
    Unknown or missing declarations pass through unchanged. A valid
    suppression line is omitted from the visible transcript only.
    """
    metadata.augmentation_contract_version = (
        STEERING_RESPONSE_CONTRACT_VERSION
    )
    metadata.augmentation_contract_status = "incomplete"
    metadata.augmentation_suppression_reason = None

    pending = ""
    header_checked = False
    decision = "invalid"
    reason = None
    answer_present = False

    for chunk in chunks:
        raw_chunks.append(chunk)

        if header_checked:
            answer_present |= bool(chunk.strip())
            yield chunk
            continue

        pending += chunk
        first, separator, rest = pending.partition("\n")

        # Wait only while a recognized header remains possible.
        if not separator and len(pending) <= MAX_HEADER_CHARS:
            candidate = pending.lstrip()

            if any(
                prefix.startswith(candidate)
                or candidate.startswith(prefix)
                for prefix in (INVITATION_PREFIX, SUPPRESSION_PREFIX)
            ):
                continue

        header_checked = True

        if separator:
            decision, reason = parse_steering_header(first)

        if decision == "invalid":
            yield pending

        else:
            if decision == "invited":
                yield first + separator

            if rest:
                answer_present = bool(rest.strip())
                yield rest

        pending = ""

    # An unterminated declaration cannot establish a complete answer.
    if pending:
        pending_decision, _ = parse_steering_header(pending)

        if pending_decision != "suppressed":
            yield pending

    # Length-limited or interrupted generation is not a completed
    # contract, even if a recognizable first line was received.
    if metadata.finish_reason != "stop":
        return

    if decision != "invalid" and answer_present:
        metadata.augmentation_contract_status = decision

        if decision == "suppressed":
            metadata.augmentation_suppression_reason = reason

    else:
        metadata.augmentation_contract_status = "invalid"