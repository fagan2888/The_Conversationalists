"""
Live cumulative steering profiles and trajectories.

HIGH-LEVEL OVERVIEW
-------------------
Translate captured per-turn steering classifications into
prefix-observable measurements compatible with the historical
benchmark methodology established in notebook 3.1.4.

DATA FLOW
---------
steering_service.py
        |
        v
Stored per-turn steering predictions
        |
        v
steering_profile.py
        |
        +--> Current cumulative steering profile
        +--> Longitudinal steering trajectory
        +--> Historical benchmark comparison
        +--> QA diagnostics

MEASUREMENT INVARIANTS
----------------------
- Each tactic is measured independently.
- Valid No Steering contributes to the denominator.
- Unavailable predictions are excluded from the denominator.
- Uncertain No Steering remains an available observation.
- Unavailable predictions interrupt consecutive tactic runs.
- Task boundaries are never crossed.
- Future turns never enter an earlier prefix.
- Rendering never triggers additional model inference.

This module performs deterministic calculations only.
It has no dependency on Streamlit or the hosted LLM.
"""


# ============================================================
# 1. FROZEN TAXONOMY
# ============================================================

STEERING_LABELS = (
    "goal_specification",
    "context_provision",
    "requirements_constraints",
    "clarification_elaboration",
    "correction_revision",
    "approach_exploration_brainstorming",
    "verification_challenge",
    "collaborative_task_management",
)


# ============================================================
# 2. READ CAPTURED CLASSIFICATION RESULTS
# ============================================================

def read_observation(turn: dict) -> dict:
    """
    Interpret a previously captured steering prediction.

    An empty set of detected tactics is valid No Steering.
    None represents an unavailable prediction.

    Preserve this distinction throughout cumulative measurement.
    """

    analysis = turn.get("steering_analysis") or {}

    prediction = analysis.get("prediction") or {}

    if prediction.get("inference_status") != "ok":

        return {
            "available": False,
            "tactics": None,
            "uncertain_no_steering": False,
        }

    # Use the canonical tactic identifiers returned by the
    # frozen inference interface.
    labels = prediction["tactics"]

    if not isinstance(labels, (list, tuple)):

        raise ValueError(
            "Invalid steering tactic collection."
        )

    tactics = set(labels)

    unknown = tactics.difference(STEERING_LABELS)

    if unknown:

        raise ValueError(
            f"Unknown steering tactics: {unknown}"
        )

    if len(labels) != len(tactics):

        raise ValueError(
            "Duplicate steering tactic identifiers."
        )

    no_steering = bool(prediction["no_steering"])

    if no_steering != (len(tactics) == 0):

        raise ValueError(
            "Inconsistent No Steering classification."
        )

    uncertain = bool(
        prediction.get("uncertain_no_steering", False)
    )

    if uncertain and not no_steering:

        raise ValueError(
            "Uncertain No Steering requires "
            "a valid zero-tactic prediction."
        )

    return {
        "available": True,
        "tactics": tactics,
        "uncertain_no_steering": uncertain,
    }


# ============================================================
# 3. SELECT THE PREDICTION-TIME TASK PREFIX
# ============================================================

def task_prefix(state: dict, turn_id: str) -> list:
    """
    Retrieve the target turn and its preceding task turns.

    Earlier analytical tasks and subsequent turns are excluded.
    Stable turn identifiers allow inspection of historical
    prefixes without introducing future information.
    """

    turns = state["turns"]

    for index, target in enumerate(turns):

        if target["turn_id"] == turn_id:
            break

    else:

        raise ValueError("Target turn not found.")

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

    return prefix


# ============================================================
# 4. CONSTRUCT INCREMENTAL STEERING MEASUREMENTS
# ============================================================

def trajectory_for_turn(state: dict, turn_id: str) -> list:
    """
    Calculate cumulative steering measurements at every
    task-relative position through the target turn.

    Returns one immutable-by-convention snapshot per prefix.

    The snapshots retain sufficient measurements for profile
    visualization, longitudinal analysis, and QA inspection.
    """

    prefix = task_prefix(state, turn_id)

    # Initialize independent counters for all eight tactics.
    counts = {
        label: 0
        for label in STEERING_LABELS
    }

    current_runs = counts.copy()

    max_runs = counts.copy()

    n_available = 0

    n_uncertain = 0

    trajectory = []

    # Advance chronologically through the task prefix.
    for turn in prefix:

        position = turn["task_position"]

        observation = read_observation(turn)

        available = observation["available"]

        tactics = observation["tactics"] or set()

        if available:

            n_available += 1

        if observation["uncertain_no_steering"]:

            n_uncertain += 1

        measurements = {}

        # ----------------------------------------------------
        # 4.1 Update tactic-level measurements
        # ----------------------------------------------------

        for label in STEERING_LABELS:

            present = available and label in tactics

            if present:

                counts[label] += 1

                current_runs[label] += 1

                max_runs[label] = max(
                    max_runs[label],
                    current_runs[label],
                )

            else:

                # Both observed absence and unavailable
                # predictions interrupt consecutive runs.
                current_runs[label] = 0

            count = counts[label]

            measurements[label] = {

                # Unavailable current presence is not False.
                "current_presence": (
                    present if available else None
                ),

                # Cumulative tactic occurrence count.
                "count": count,

                # Presence anywhere in the observed prefix.
                "cumulative_presence": (
                    count > 0 if n_available else None
                ),

                # Frozen 3.1.4 density denominator.
                "density": (
                    count / n_available
                    if n_available
                    else None
                ),

                "repeated": (
                    count >= 2 if n_available else None
                ),

                # Consecutive tactic usage.
                "current_run": current_runs[label],

                "max_run": max_runs[label],
            }

        # ----------------------------------------------------
        # 4.2 Capture the prefix measurement
        # ----------------------------------------------------

        trajectory.append({

            "turn_id": turn["turn_id"],

            "task_id": turn["task_id"],

            "position": position,

            "n_observed_turns": position,

            "n_available_turns": n_available,

            "n_unavailable_turns": position - n_available,

            "n_uncertain_no_steering": n_uncertain,

            "prediction_available": available,

            "coverage": n_available / position,

            "tactics": measurements,
        })

    return trajectory


# ============================================================
# 5. CURRENT STEERING PROFILE
# ============================================================

def profile_for_turn(state: dict, turn_id: str) -> dict:
    """
    Return the cumulative steering profile through one turn.

    Reuse the trajectory implementation to ensure the profile
    and longitudinal visualization cannot diverge.
    """

    return trajectory_for_turn(
        state,
        turn_id,
    )[-1]