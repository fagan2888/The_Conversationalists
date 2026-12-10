"""
Live trailing Aggravation measurement.

HIGH-LEVEL OVERVIEW
-------------------
This module implements the frozen probability-based measurement
published in research notebook 3.1.2.

It receives stored DSAT predictions and calculates Aggravation
using the current user turn and immediately preceding user turn
within the same analytical task.

DATA FLOW
---------
dsat_service.py
        |
        v
Stored per-turn DSAT scores and decisions
        |
        v
aggravation.py
        |
        +--> Current Aggravation measurement
        +--> Longitudinal trajectory
        +--> Window diagnostics for QA inspection

MEASUREMENT RULES
-----------------
- Trailing window: two user turns.
- Minimum observed turns: one.
- Definition: arithmetic mean of observed DSAT scores.
- Missing signals are excluded, not converted to zero.
- Uncertain but available predictions remain observed.
- Task boundaries are never crossed.
- Future observations never enter the current measurement.

The module implements the live trailing representation only.
Retrospective episode summaries and forward research outcomes
are outside this module's current scope.
"""

import hashlib
import json
import math

from pathlib import Path


# ============================================================
# 1. FROZEN MEASUREMENT CONTRACT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT
    / "data"
    / "local_artifacts"
    / "3.1.2"
    / "final"
)

MEASURE_VERSION = "flow-aggravation-1.0.0"

WINDOW = 2

MIN_OBSERVED = 1


def verify_specification(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict:
    """
    Verify the original published measurement specification.

    Call this during application initialization so that an
    incompatible measurement artifact cannot silently change
    the meaning of live Aggravation.
    """

    artifact_dir = Path(artifact_dir)

    spec_path = (
        artifact_dir / "flow_aggravation_specification.json"
    )

    manifest_path = (
        artifact_dir / "flow_aggravation_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    raw_spec = spec_path.read_bytes()

    expected_hash = manifest["artifacts"][
        spec_path.name
    ]["sha256"]

    actual_hash = hashlib.sha256(
        raw_spec
    ).hexdigest()

    if actual_hash != expected_hash:

        raise ValueError(
            "Aggravation specification checksum mismatch."
        )

    spec = json.loads(raw_spec)

    measure = spec["measures"]["aggravation"]

    if (
        spec["measure_version"] != MEASURE_VERSION
        or manifest["measure_version"] != MEASURE_VERSION
        or spec["window"] != WINDOW
        or spec["definition"] != "probability"
        or spec["min_observed_turns"] != MIN_OBSERVED
        or measure["signal"] != "dsat"
        or measure["signal_status"] != "restricted"
        or measure["signal_method"] != "detector_optimized"
        or spec["measures"]["flow"]["signal_status"] != "unavailable"
    ):

        raise ValueError(
            "Unexpected Aggravation measurement configuration."
        )

    return spec


# ============================================================
# 2. DETERMINE WHETHER A DSAT SIGNAL IS OBSERVED
# ============================================================

def observed_score(
    analysis: dict | None,
) -> float | None:
    """
    Return an eligible DSAT score or an unavailable observation.

    Notebook 3.1.2 defines an observation as a nonmissing
    binary decision from an approved or restricted signal.

    A valid negative classification is still an observation.
    Its continuous score contributes to the probability measure.
    """

    if analysis is None:

        return None

    if analysis.get("inference_status") != "ok":

        return None

    if analysis.get("dsat_status") not in {
        "approved",
        "restricted",
    }:

        return None

    # False is an observed negative prediction. It must not
    # be confused with None, which means no decision exists.
    if analysis.get("dsat_pred") is None:

        return None

    score = analysis.get("dsat_score")

    # A valid detector decision must have a corresponding
    # valid probability under the approved runtime contract.
    #
    # Inconsistent inputs are rejected rather than allowing
    # a missing probability to depress Aggravation.
    if score is None:

        raise ValueError(
            "Observed DSAT decision lacks its probability."
        )

    score = float(score)

    if not math.isfinite(score) or not 0 <= score <= 1:

        raise ValueError(
            "Observed DSAT probability is invalid."
        )

    return score


# ============================================================
# 3. CALCULATE A TRAILING MEASUREMENT
# ============================================================

def trailing_aggravation(
    observations: list[dict | None],
) -> dict:
    """
    Calculate Aggravation at the final supplied task position.

    Parameters
    ----------
    observations : list
        One DSAT analysis record per task turn, in chronological
        order. Include None placeholders for unavailable turns.

    Returns
    -------
    dict
        Aggravation and the exact window diagnostics.

    Important
    ---------
    Select the last two turn positions BEFORE excluding missing
    observations. Filtering first would create an incorrect
    variable-length historical window.
    """

    position = len(observations)

    # Preserve the two-turn positional window, including
    # unavailable observations.
    window_records = observations[-WINDOW:]

    scores = [
        observed_score(record)
        for record in window_records
    ]

    available = [
        score
        for score in scores
        if score is not None
    ]

    n_observed = len(available)

    valid = n_observed >= MIN_OBSERVED

    numerator = sum(available)

    # Zero observed turns means unavailable, not zero aggravation.
    value = (
        numerator / n_observed
        if valid
        else None
    )

    return {
        "aggravation": value,
        "aggravation_n_observed": n_observed,
        "aggravation_valid": valid,

        # Window completeness is positional, not observational.
        # A two-turn window can be complete but partially observed.
        "aggravation_window_complete": position >= WINDOW,

        "task_position": position,
        "window_size": WINDOW,
        "window_positions": list(
            range(
                max(1, position - WINDOW + 1),
                position + 1,
            )
        ),

        # Retain the actual intermediate calculation for QA.
        "window_scores": scores,
        "numerator": numerator,
        "denominator": n_observed,

        "definition": "probability",
        "measure_version": MEASURE_VERSION,
        "signal_status": "restricted",
    }


# ============================================================
# 4. APPLICATION STATE ADAPTER
# ============================================================

def aggravation_for_turn(
    state: dict,
    turn_id: str,
) -> dict:
    """
    Calculate Aggravation through the selected user turn.

    The target turn's DSAT prediction must have been attempted
    before this function is called.

    Supports retrospective inspection without incorporating
    later task turns or crossing analytical task boundaries.
    """

    turns = state["turns"]

    for index, target in enumerate(turns):

        if target["turn_id"] == turn_id:
            break

    else:

        raise ValueError("Target turn not found.")

    # Include the target turn, unlike the preceding-response
    # context used to calculate its DSAT prediction.
    prefix = [
        turn
        for turn in turns[:index + 1]
        if turn["task_id"] == target["task_id"]
    ]

    positions = [
        turn["task_position"]
        for turn in prefix
    ]

    if positions != list(range(1, len(prefix) + 1)):

        raise ValueError(
            "Task positions are not contiguous."
        )

    if "dsat_analysis" not in target:

        raise ValueError(
            "Target DSAT inference has not been attempted."
        )

    # Missing or failed observations retain their original
    # positions in the task history.
    observations = [
        turn.get("dsat_analysis")
        for turn in prefix
    ]

    result = trailing_aggravation(observations)

    result["turn_id"] = turn_id

    result["task_id"] = target["task_id"]

    result["window_turn_ids"] = [
        turn["turn_id"]
        for turn in prefix[-WINDOW:]
    ]

    return result