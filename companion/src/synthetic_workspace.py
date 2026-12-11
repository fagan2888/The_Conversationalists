"""
Synthetic conversation workspace for application QA.

HIGH-LEVEL OVERVIEW
-------------------
Generate controlled user-assistant conversations without requesting
responses from the hosted conversational LLM. Run the actual analytical
services against scripted dialogue to exercise the integrated pipeline.

DATA FLOW
---------
Scripted user prompt
    -> register user turn
    -> real behavioral feature extraction
    -> real steering classification
    -> real DSAT detection
    -> real Aggravation measurement
    -> scripted assistant response
    -> real recommendation selection
    -> simulated recommendation presentation.

ARCHITECTURAL RESPONSIBILITIES
------------------------------
- Generate reproducible conversational content.
- Reuse existing conversation lifecycle functions.
- Reuse cached analytical services.
- Exercise the actual recommendation adapter.
- Maintain independent synthetic conversation and event state.
- Report generation progress to the calling application.

INVARIANTS
----------
- No Groq requests.
- No fabricated classifier probabilities.
- No fabricated token consumption or provider latency.
- No modification of the live conversation.
- No filesystem writes.
- Synthetic presentation is distinguished from human exposure.
- Synthetic results are not evidence of intervention efficacy.
"""

from time import perf_counter

from .conversation_state import (
    new_id,
    utc_now,
    create_conversation,
    submit_prompt,
    complete_turn,
)
from .aggravation import aggravation_for_turn
from .recommendation_service import (
    synchronize_recommendations,
    record_display,
)
from .event_log import record_event

# ============================================================
# 1. SUPPORTED STRESS-TEST LENGTHS
# ============================================================

SUPPORTED_TURN_COUNTS = (10, 25, 41, 42, 100, 500)
SYNTHETIC_SCENARIO_VERSION = "conference-planning-1.0.0"

# ============================================================
# 2. SCRIPTED CONVERSATIONAL SCENARIO
# ============================================================

# The scenario contains different conversational steering behaviors,
# including goal establishment, context, requirements, clarification,
# revision, approach selection, verification and collaboration management.
#
# These are test inputs, not manually assigned ground-truth classifications.
# The actual model determines which tactics are detected.
# Longer conversations cycle through these scripted exchanges.

SCRIPTED_EXCHANGES = (
    (
        "I want to develop a practical plan for organizing "
        "a two-day sales conference.",
        "We can organize the plan around conference objectives, "
        "audience, venue, agenda, budget and execution milestones.",
    ),
    (
        "For context, our company has 150 employees across "
        "three regional sales teams. Most attendees will "
        "be traveling from outside the city.",
        "The plan should account for travel arrangements, "
        "accommodation and coordination across regional teams.",
    ),
    (
        "Keep the total budget below $75,000. Include "
        "travel, accommodation, catering and venue costs. "
        "Present the budget as a table.",
        "A preliminary budget could allocate $25,000 to travel, "
        "$20,000 to accommodation, $15,000 to venue costs, "
        "$10,000 to catering and $5,000 to contingency.",
    ),
    (
        "What exactly do you mean by contingency? "
        "Does it include unexpected travel expenses?",
        "Contingency is a reserve for unplanned expenses, "
        "including travel changes, equipment failures and "
        "other unexpected event costs.",
    ),
    (
        "No, that budget is not quite right. Reduce venue "
        "spending and allocate more money to accommodation. "
        "Please revise the previous breakdown.",
        "The revised allocation shifts $5,000 from venue "
        "expenses to accommodation while retaining the "
        "overall budget limit.",
    ),
    (
        "Instead of starting with the budget, work backward "
        "from the desired conference outcomes. Then develop "
        "the agenda and estimate the associated costs.",
        "We can establish measurable conference outcomes, "
        "design sessions around those outcomes and then "
        "calculate the required resources.",
    ),
    (
        "Check whether the revised budget adds up to "
        "$75,000. Show your calculation and identify "
        "any inconsistencies.",
        "The revised allocations total $75,000. "
        "The contingency allocation remains unchanged.",
    ),
    (
        "Let's work collaboratively. Ask me one question "
        "at a time and wait for my answer before developing "
        "the next part of the plan.",
        "Understood. What is the most important outcome "
        "you want attendees to achieve?",
    ),
    (
        "The primary objective is to improve regional "
        "sales collaboration. We also want to introduce "
        "our new enterprise sales strategy.",
        "The agenda can prioritize cross-regional workshops "
        "and sessions introducing the enterprise strategy.",
    ),
    (
        "Create a concise two-day agenda with no more "
        "than six sessions per day. Include breaks "
        "and a networking activity.",
        "Day one can focus on strategy and regional priorities. "
        "Day two can emphasize collaborative workshops, "
        "implementation planning and networking.",
    ),
    (
        "That still feels too generic. Make the workshops "
        "more concrete and provide examples of activities "
        "that participants would actually complete.",
        "Workshop activities could include shared account "
        "planning, regional opportunity mapping and "
        "cross-team sales scenario exercises.",
    ),
    (
        "Thanks, that helps.",
        "You're welcome. We can refine the implementation "
        "details whenever you're ready.",
    ),
)


# ============================================================
# 3. SYNTHETIC EVENT CAPTURE
# ============================================================

def _record_synthetic_event(events, state, event_type, *, turn=None):
    """
    Reuse the standard event recorder while explicitly identifying
    the synthetic origin of each event.
    """
    event = record_event(events, state, event_type, turn=turn)
    event["data_origin"] = "synthetic"
    return event


# ============================================================
# 4. SIMULATED RECOMMENDATION PRESENTATION
# ============================================================

def _simulate_presentation(record):
    """
    Simulate presentation of every selected recommendation.

    Exercise the frozen policy's exposure-dependent recency and
    recommendation history mechanisms. Simulated exposure must
    never be interpreted as evidence of actual human engagement.
    """
    if record is None or record["status"] != "ready":
        return

    selected_ids = record.get("selected_ids", [])

    if selected_ids:
        record_display(record, selected_ids)


# ============================================================
# 5. GENERATE SYNTHETIC WORKSPACE
# ============================================================

def build_synthetic_workspace(
    n_turns,
    *,
    steering_service,
    steering_lock,
    dsat_service,
    dsat_lock,
    progress_callback=None,
):
    """
    Construct an independent synthetic conversation.

    Parameters
    ----------
    n_turns:
        Number of scripted user-assistant exchanges.
    steering_service:
        Existing cached frozen steering service.
    steering_lock:
        Lock protecting the shared steering service.
    dsat_service:
        Existing cached frozen DSAT service.
    dsat_lock:
        Lock protecting the shared DSAT service.
    progress_callback:
        Optional callable accepting completed and total turns.

    Returns
    -------
    dict
        Independent conversation state, lifecycle events and
        measured synthetic generation duration.

    Notes
    -----
    Analytical inference occurs before the current scripted assistant
    response is recorded, matching live inference.

    Unexpected analytical failures abort generation rather than
    silently substituting invented measurements.
    """
    if n_turns not in SUPPORTED_TURN_COUNTS:
        raise ValueError("Unsupported synthetic conversation length.")

    generation_start = perf_counter()

    # --------------------------------------------------------
    # 5.1 Initialize isolated synthetic state
    # --------------------------------------------------------

    # Use a separate session identifier to prevent synthetic
    # records from sharing live session identities.
    state = create_conversation(f"synthetic-{new_id()}")
    state["data_origin"] = "synthetic"
    state["synthetic_scenario"] = SYNTHETIC_SCENARIO_VERSION
    state["synthetic_exposure_policy"] = (
        "simulate_all_selected_messages_presented"
    )

    events = []
    _record_synthetic_event(events, state, "conversation_started")

    # --------------------------------------------------------
    # 5.2 Process opening recommendation
    # --------------------------------------------------------

    opening = synchronize_recommendations(state)
    _simulate_presentation(opening)

    # --------------------------------------------------------
    # 5.3 Generate scripted exchanges
    # --------------------------------------------------------

    for index in range(n_turns):
        # Cycle through the dialogue scenario. The resulting
        # conversation is a workload fixture, not naturalistic dialogue.
        prompt, response = SCRIPTED_EXCHANGES[
            index % len(SCRIPTED_EXCHANGES)
        ]

        # A. Register the original synthetic prompt.
        turn = submit_prompt(state, prompt)
        turn["data_origin"] = "synthetic"
        _record_synthetic_event(
            events, state, "prompt_submitted", turn=turn
        )

        # B. Execute actual steering inference using the cached service.
        with steering_lock:
            steering_analysis = steering_service.analyze_turn(
                state, turn["turn_id"]
            )

        steering_analysis["captured_at"] = utc_now()
        turn["steering_analysis"] = steering_analysis

        if steering_analysis["prediction"]["inference_status"] != "ok":
            raise RuntimeError(
                f"Synthetic steering inference unavailable "
                f"at Turn {index + 1}."
            )

        # C. Execute actual DSAT inference.
        with dsat_lock:
            dsat_analysis = dsat_service.analyze_turn(
                state, turn["turn_id"]
            )

        dsat_analysis["captured_at"] = utc_now()
        turn["dsat_analysis"] = dsat_analysis

        if dsat_analysis.get("inference_status") != "ok":
            raise RuntimeError(
                f"Synthetic DSAT inference unavailable "
                f"at Turn {index + 1}."
            )

        # D. Calculate actual trailing Aggravation.
        measurement_start = perf_counter()
        aggravation_analysis = aggravation_for_turn(
            state, turn["turn_id"]
        )
        aggravation_analysis["calculation_ms"] = (
            perf_counter() - measurement_start
        ) * 1000
        aggravation_analysis["captured_at"] = utc_now()
        aggravation_analysis["measurement_status"] = "ok"
        turn["aggravation_analysis"] = aggravation_analysis

        # E. Record the scripted assistant response only after
        # prediction-time analysis has completed.
        # Do not invent provider latency, tokens or finish reasons.
        complete_turn(
            turn,
            response,
            {"model": "synthetic-fixture"},
        )

        # Use a distinct event type so synthetic completion is
        # not counted as a successful Groq request.
        _record_synthetic_event(
            events, state, "synthetic_turn_completed", turn=turn
        )

        # F. Execute the actual recommendation policy and
        # simulate presentation of the selected messages.
        recommendation = synchronize_recommendations(state)

        if recommendation is None:
            raise RuntimeError(
                f"No captured recommendation record "
                f"at Turn {index + 1}."
            )

        _simulate_presentation(recommendation)

        # G. Report progress to the calling application.
        if progress_callback is not None:
            progress_callback(index + 1, n_turns)

    # --------------------------------------------------------
    # 5.4 Validate generated state
    # --------------------------------------------------------

    if len(state["turns"]) != n_turns:
        raise RuntimeError("Unexpected synthetic conversation length.")

    for position, turn in enumerate(state["turns"], start=1):
        if turn["status"] != "complete":
            raise RuntimeError(
                "Synthetic conversation contains an unresolved exchange."
            )

        if turn["task_position"] != position:
            raise RuntimeError("Invalid synthetic task positions.")

    # Measure actual generation duration independently of
    # conversational provider performance.
    elapsed = perf_counter() - generation_start
    state["synthetic_generation_seconds"] = elapsed

    return {
        "state": state,
        "events": events,
        "elapsed_seconds": elapsed,
    }