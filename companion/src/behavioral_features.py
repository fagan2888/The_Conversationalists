"""
Prediction-time numerical features for the frozen SVM-03 classifier.

Research provenance
-------------------
1.1.4: 27 prompt, response, and cross-message features.
1.2.4: Historical assistant-response timing.
1.4.1: Number of completed prior exchanges.

Only the current prompt and preceding exchanges in the current task
are eligible. The target assistant response is never a predictor.

The frozen bundle handles imputation, scaling, and text preprocessing.
"""

import re
from datetime import datetime


# ============================================================
# Shared feature definitions
# ============================================================

NAN = float("nan")

# Exact Phase I list-marker pattern: line-initial bullets or numbered
# markers followed by spaces/tabs. Do not broaden to arbitrary Markdown.
LIST_MARKER = re.compile(
    r"(?m)^[ \t]*(?:[-*+][ \t]+|[0-9]+\.[ \t]+)"
)

# Count individual ASCII digits, not numerical values or all
# Unicode characters recognized as digits.
ASCII_DIGIT = re.compile(r"[0-9]")


# ============================================================
# Basic text measurement utilities
# ============================================================

def _text_stats(text: str | None, prefix: str) -> dict:
    """
    Calculate the six literal text measurements from 1.1.4.

    None means that the preceding message does not exist. Its features
    are undefined. An observed empty message instead has zero counts.

    Character counts include whitespace; word counts use split().
    """

    if text is None:
        values = (NAN,) * 6

    else:
        values = (
            len(text),
            len(text.split()),
            text.count("?"),
            len(ASCII_DIGIT.findall(text)),
            len(LIST_MARKER.findall(text)),
            int("```" in text),
        )

    # Prefix allows the same measurement implementation to be
    # reused for current prompts and preceding assistant responses.
    names = (
        "char_count",
        "word_count",
        "question_mark_count",
        "digit_count",
        "list_marker_count",
        "has_code_fence",
    )

    return {
        f"{prefix}_{name}": value
        for name, value in zip(names, values)
    }


def _ratio(numerator: float, denominator: float) -> float:
    """
    Divide without inventing measurements for zero denominators.

    Missing numerical values propagate through ordinary arithmetic.
    """

    return numerator / denominator if denominator != 0 else NAN


def _jaccard(a: str | None, b: str | None) -> float:
    """
    Return lexical Jaccard overlap using the original tokenization.

    Punctuation remains attached to words. Repetition does not increase
    overlap. Missing text and empty unions are undefined, whereas one
    empty and one nonempty word set produce zero overlap.

    This is lexical similarity, not semantic similarity.
    """

    if a is None or b is None:
        return NAN

    # Apply only lowercase conversion and whitespace splitting.
    # Do not perform stemming, punctuation removal, or stopword removal.
    left = set(a.lower().split())
    right = set(b.lower().split())

    union = left | right

    return len(left & right) / len(union) if union else NAN


# ============================================================
# Historical assistant timing
# ============================================================

def _parse_timestamp(value: str | None) -> datetime | None:
    """
    Parse a timezone-aware timestamp.

    Missing or invalid timestamp values remain unavailable.
    """

    if not isinstance(value, str):
        return None

    try:
        timestamp = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except ValueError:
        return None

    # Reject timezone-naive timestamps to avoid comparing
    # ambiguous local times across environments.
    return timestamp if timestamp.utcoffset() is not None else None


def _historical_gap(prior_turns: list[dict]) -> float:
    """
    Measure A(t-1) minus A(t-2), in minutes, as defined in 1.2.4.

    Live completion timestamps proxy the historical assistant timestamps.

    The first two task turns have insufficient history. A reversed
    timestamp order is a chronology error, not a valid observation.
    """

    # Two completed preceding responses are required.
    if len(prior_turns) < 2:
        return NAN

    earlier = _parse_timestamp(
        prior_turns[-2].get("assistant_completed_at")
    )

    latest = _parse_timestamp(
        prior_turns[-1].get("assistant_completed_at")
    )

    # Preserve missingness if either timestamp is unavailable.
    if earlier is None or latest is None:
        return NAN

    gap = (latest - earlier).total_seconds() / 60

    # The original feature engineering notebook explicitly
    # rejects negative historical timing intervals.
    if gap < 0:
        raise ValueError(
            "Historical assistant timestamps are out of order."
        )

    return gap


# ============================================================
# Core behavioral feature extraction
# ============================================================

def extract_behavioral_features(
    user_prompt: str,
    prior_turns: list[dict],
) -> dict:
    """
    Calculate the 29 frozen numerical inputs for one user turn.

    Parameters
    ----------
    user_prompt : str
        Original current user message, without stripping or rewriting.

    prior_turns : list[dict]
        Complete same-task exchanges in chronological order. Each has
        user_prompt and assistant_response, plus an optional
        assistant_completed_at timestamp. No current/future exchange.

    Returns
    -------
    dict
        Features in the frozen configuration order; unavailable values
        are NaN. No imputation or rounding is performed here.

    Raises
    ------
    ValueError
        Invalid prompt, non-text historical content, or reversed times.
    """

    # --------------------------------------------------------
    # Validate and normalize input
    # --------------------------------------------------------

    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError(
            "Current prompt must contain nonempty text."
        )

    # Historical source nulls within existing exchanges were normalized
    # to empty strings in 1.1.4. Do not mutate the original turn records.
    history = []

    for turn in prior_turns:

        normalized = dict(turn)

        for key in ("user_prompt", "assistant_response"):

            value = turn[key]

            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"Historical {key} must be text or None."
                )

            normalized[key] = "" if value is None else value

        history.append(normalized)

    # None is reserved for a nonexistent preceding exchange (turn 1).
    previous_prompt = history[-1]["user_prompt"] if history else None

    previous_response = (
        history[-1]["assistant_response"] if history else None
    )

    # --------------------------------------------------------
    # Calculate shared text measurements
    # --------------------------------------------------------

    # WF-03.01a / WF-03.02a: current text, preceding prompt, and
    # signed changes. NaN arithmetic preserves first-turn missingness.
    current = _text_stats(user_prompt, "prompt")
    previous = _text_stats(previous_prompt, "previous_prompt")
    response = _text_stats(previous_response, "previous_response")

    # Short aliases make the numerical relationships easier to read.
    # c = current, p = previous prompt, a = previous assistant.
    # Second character denotes character or word count.
    cc = current["prompt_char_count"]
    cw = current["prompt_word_count"]

    pc = previous["previous_prompt_char_count"]
    pw = previous["previous_prompt_word_count"]

    ac = response["previous_response_char_count"]
    aw = response["previous_response_word_count"]

    # Signed changes preserve whether prompting became longer or shorter.
    dc = cc - pc
    dw = cw - pw

    # --------------------------------------------------------
    # Assemble the frozen 29-feature contract
    # --------------------------------------------------------

    return {

        # Group 1: six literal properties of the current prompt.
        **current,

        # Group 2: preceding user prompt and direction of change.
        "previous_prompt_char_count": pc,
        "previous_prompt_word_count": pw,

        "prompt_char_change": dc,
        "prompt_word_change": dw,

        "prompt_char_relative_change": _ratio(dc, pc),
        "prompt_word_relative_change": _ratio(dw, pw),

        "prompt_previous_jaccard": _jaccard(
            user_prompt,
            previous_prompt,
        ),

        # Group 3: running prompt volume, including the current prompt.
        "cumulative_prompt_chars": cc + sum(
            len(t["user_prompt"]) for t in history
        ),

        "cumulative_prompt_words": cw + sum(
            len(t["user_prompt"].split()) for t in history
        ),

        # Group 4: preceding assistant response (WF-04.01a).
        **response,

        # Group 5: cross-message length ratios and lexical similarity
        # (WF-04.02a). No comparison uses the target assistant response.
        "previous_response_to_prompt_char_ratio": _ratio(ac, pc),

        "previous_response_to_prompt_word_ratio": _ratio(aw, pw),

        "current_prompt_to_previous_response_char_ratio": _ratio(cc, ac),

        "current_prompt_to_previous_response_word_ratio": _ratio(cw, aw),

        "previous_exchange_jaccard": _jaccard(
            previous_prompt,
            previous_response,
        ),

        "current_prompt_previous_response_jaccard": _jaccard(
            user_prompt,
            previous_response,
        ),

        # Group 6: historical timing.
        "historical_assistant_gap_minutes": _historical_gap(history),

        # Group 7: task-relative progression.
        "n_prior_exchanges": len(history),
    }


# ============================================================
# Application state adapter
# ============================================================

def features_for_turn(state: dict, turn_id: str) -> dict:
    """
    Adapt application conversation state to prediction-time features.

    Locate the target turn and use only preceding completed exchanges
    with the same task ID. This also supports retrospective QA without
    leaking responses that arrived after the target prompt.

    Raise if task history is incomplete or inconsistent. The caller must
    distinguish unavailable inference from a valid No Steering decision.
    """

    turns = state["turns"]

    # Locate the target exchange by stable identifier rather than
    # assuming it is always the last exchange in the conversation.
    for index, target in enumerate(turns):

        if target["turn_id"] == turn_id:
            break

    else:
        raise ValueError(
            "Target turn was not found in conversation state."
        )

    # Do not use current_task_turns(): the target may belong to an earlier
    # task, and that helper can include the target itself or future turns.
    prior = [
        turn for turn in turns[:index]
        if turn["task_id"] == target["task_id"]
    ]

    # The classifier expects completed preceding exchanges.
    # Do not silently omit unresolved exchanges from analytical history.
    if any(turn["status"] != "complete" for turn in prior):
        raise ValueError(
            "Target turn has unresolved prior task history."
        )

    # Verify the task sequence rather than silently accepting
    # incomplete or incorrectly ordered analytical history.
    if [
        turn["task_position"] for turn in prior
    ] != list(range(1, len(prior) + 1)):

        raise ValueError(
            "Prior task positions are not contiguous."
        )

    if target["task_position"] != len(prior) + 1:
        raise ValueError(
            "Target task position does not match prior history."
        )

    return extract_behavioral_features(
        target["user_prompt"],
        prior,
    )