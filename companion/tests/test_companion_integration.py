"""
Companion application integration and regression tests.

HIGH-LEVEL OVERVIEW
-------------------
Validate the integration of conversation state, frozen analytical
services, recommendation decisions, historical benchmarks and
research exports.

DATA FLOW
---------
Controlled conversation inputs
    -> conversation lifecycle
    -> real analytical inference
    -> recommendation decisions
    -> historical comparisons
    -> QA presentation and research export.

TESTING STRATEGY
----------------
Generate one shared 42-turn synthetic conversation and reuse
its captured measurements across integration tests.

Use controlled lifecycle fixtures to test failures, retries,
discarded turns and analytical task boundaries.

INVARIANTS
----------
- No hosted LLM requests.
- No modification of frozen research artifacts.
- No fabricated analytical predictions.
- No persistent conversational data.
- No repeated synthetic generation between tests.
"""

import json
import unittest

from copy import deepcopy
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import pandas as pd

from companion.src.conversation_state import (
    create_conversation,
    start_new_task,
    current_task_turns,
    submit_prompt,
    complete_turn,
    fail_turn,
)
from companion.src.steering_service import SteeringService
from companion.src.dsat_service import DSATService
from companion.src.aggravation import verify_specification
from companion.src.steering_profile import profile_for_turn
from companion.src.benchmark_service import (
    BenchmarkService,
    PRIMARY_REFERENCE,
)
from companion.src.event_log import record_event, summarize_events
from companion.src.research_export import export_research_json
from companion.src.synthetic_workspace import build_synthetic_workspace
from companion.src.profile_ui import render_profile_qa


# ============================================================
# 1. CONVERSATION LIFECYCLE TESTS
# ============================================================

class TestConversationLifecycle(unittest.TestCase):
    """Validate state transitions independently of hosted inference."""

    def setUp(self):
        self.state = create_conversation("integration-test")
        self.events = []
        record_event(self.events, self.state, "conversation_started")

    def test_task_boundaries(self):
        """A new analytical task must preserve conversation history."""
        first_task_id = self.state["task_id"]

        first = submit_prompt(self.state, "First task prompt.")
        complete_turn(first, "First task response.", {})

        start_new_task(self.state)

        self.assertNotEqual(self.state["task_id"], first_task_id)
        self.assertEqual(len(self.state["turns"]), 1)
        self.assertEqual(len(current_task_turns(self.state)), 0)

        second = submit_prompt(self.state, "Second task prompt.")
        complete_turn(second, "Second task response.", {})

        self.assertEqual(second["conversation_position"], 2)
        self.assertEqual(second["task_position"], 1)
        self.assertEqual(len(current_task_turns(self.state)), 1)

    def test_retry_preserves_turn_identity(self):
        """A retry must not register a second user prompt."""
        turn = submit_prompt(self.state, "Retry test prompt.")
        original_id = turn["turn_id"]

        record_event(
            self.events, self.state, "prompt_submitted", turn=turn
        )

        # Simulate an unsuccessful first response attempt.
        turn["status"] = "generating"
        turn["response_attempt_number"] = 1

        record_event(
            self.events, self.state,
            "response_attempt_started", turn=turn
        )

        fail_turn(turn, "Controlled test failure.")

        record_event(
            self.events, self.state,
            "response_failed",
            turn=turn,
            error_type="TestFailure",
            http_status=413,
        )

        # Simulate the same retry transition used by app.py.
        turn["status"] = "pending"
        turn["error"] = None

        record_event(
            self.events, self.state, "response_retried", turn=turn
        )

        turn["status"] = "generating"
        turn["response_attempt_number"] = 2

        record_event(
            self.events, self.state,
            "response_attempt_started", turn=turn
        )

        complete_turn(turn, "Successful retry.", {})

        record_event(
            self.events, self.state, "response_completed", turn=turn
        )

        summary = summarize_events(self.events)

        self.assertEqual(turn["turn_id"], original_id)
        self.assertEqual(len(self.state["turns"]), 1)
        self.assertEqual(turn["status"], "complete")
        self.assertEqual(summary["response_attempts"], 2)
        self.assertEqual(summary["successful_attempts"], 1)
        self.assertEqual(summary["failed_attempts"], 1)
        self.assertEqual(summary["retries"], 1)
        self.assertEqual(summary["unresolved_attempts"], 0)
        self.assertEqual(summary["response_success_rate"], 0.5)

    def test_discard_preserves_event_history(self):
        """Discarding a turn must not erase its operational history."""
        turn = submit_prompt(self.state, "Discard test prompt.")

        record_event(
            self.events, self.state, "prompt_submitted", turn=turn
        )

        fail_turn(turn, "Controlled test failure.")

        record_event(
            self.events, self.state, "turn_discarded", turn=turn
        )

        self.state["turns"].pop()

        self.assertEqual(len(self.state["turns"]), 0)
        self.assertEqual(
            summarize_events(self.events)["discarded_turns"], 1
        )
        self.assertEqual(self.events[-1]["turn_id"], turn["turn_id"])

    def test_export_excludes_conversation_text(self):
        """Private conversational text must not enter research exports."""
        turn = submit_prompt(self.state, "PRIVATE_PROMPT_SENTINEL")
        complete_turn(turn, "PRIVATE_RESPONSE_SENTINEL", {})

        turn["steering_analysis"] = {
            "context_snapshot": {
                "history_text": "PRIVATE_CONTEXT_SENTINEL"
            }
        }

        exported = export_research_json(self.state, self.events)

        for sentinel in (
            "PRIVATE_PROMPT_SENTINEL",
            "PRIVATE_RESPONSE_SENTINEL",
            "PRIVATE_CONTEXT_SENTINEL",
        ):
            self.assertNotIn(sentinel, exported)

        data = json.loads(exported)

        self.assertEqual(data["summary"]["n_completed_turns"], 1)


# ============================================================
# 2. FROZEN ANALYTICAL PIPELINE INTEGRATION TESTS
# ============================================================

class TestAnalyticalIntegration(unittest.TestCase):
    """Exercise real analytical services without hosted LLM inference."""

    @classmethod
    def setUpClass(cls):
        # Initialize the real frozen services once for the test class.
        started = perf_counter()

        cls.steering = SteeringService()
        cls.dsat = DSATService()
        cls.benchmarks = BenchmarkService()

        verify_specification()

        print(
            f"\nAnalytical initialization: "
            f"{perf_counter() - started:.3f} s"
        )

        # Preserve an independent live-state fixture.
        cls.live_state = create_conversation("live-test-session")

        live_turn = submit_prompt(
            cls.live_state, "Original live conversation."
        )
        complete_turn(live_turn, "Original live response.", {})

        cls.live_before = deepcopy(cls.live_state)

        # Generate a single workload covering the benchmark boundary.
        cls.workspace = build_synthetic_workspace(
            42,
            steering_service=cls.steering,
            steering_lock=Lock(),
            dsat_service=cls.dsat,
            dsat_lock=Lock(),
        )

        cls.state = cls.workspace["state"]
        cls.events = cls.workspace["events"]

        print(
            f"42-turn synthetic generation: "
            f"{cls.workspace['elapsed_seconds']:.3f} s"
        )

    def test_conversation_completeness(self):
        """Every generated exchange must have complete analytical records."""
        self.assertEqual(len(self.state["turns"]), 42)

        for position, turn in enumerate(self.state["turns"], start=1):
            with self.subTest(position=position):
                self.assertEqual(turn["task_position"], position)
                self.assertEqual(turn["status"], "complete")

                self.assertEqual(
                    turn["steering_analysis"]["prediction"][
                        "inference_status"
                    ],
                    "ok",
                )

                self.assertEqual(
                    turn["dsat_analysis"]["inference_status"],
                    "ok",
                )

                self.assertEqual(
                    turn["aggravation_analysis"]["measurement_status"],
                    "ok",
                )

                self.assertIn("recommendation_analysis", turn)

    def test_outcome_measurement_bounds(self):
        """Available outcome scores must remain within their valid range."""
        for turn in self.state["turns"]:
            with self.subTest(position=turn["task_position"]):
                dsat = turn["dsat_analysis"]["dsat_score"]
                aggravation = turn["aggravation_analysis"]["aggravation"]

                if dsat is not None:
                    self.assertTrue(0 <= dsat <= 1)

                if aggravation is not None:
                    self.assertTrue(0 <= aggravation <= 1)

    def test_steering_profile_integrity(self):
        """Cumulative measurements must respect the observed task prefix."""
        for position in (1, 10, 41, 42):
            turn = self.state["turns"][position - 1]
            profile = profile_for_turn(self.state, turn["turn_id"])

            with self.subTest(position=position):
                self.assertEqual(profile["position"], position)
                self.assertEqual(profile["n_observed_turns"], position)
                self.assertEqual(profile["n_available_turns"], position)
                self.assertEqual(len(profile["tactics"]), 8)

                for values in profile["tactics"].values():
                    self.assertTrue(0 <= values["density"] <= 1)
                    self.assertLessEqual(values["count"], position)

                    self.assertAlmostEqual(
                        values["density"],
                        values["count"] / position,
                    )

    def test_benchmark_boundary(self):
        """Never substitute historical references beyond Turn 41."""
        for position in (41, 42):
            turn = self.state["turns"][position - 1]
            profile = profile_for_turn(self.state, turn["turn_id"])

            comparison = self.benchmarks.compare_profile(
                profile, PRIMARY_REFERENCE
            )

            self.assertEqual(len(comparison), 8)

            for row in comparison:
                with self.subTest(position=position, tactic=row["tactic"]):
                    if position == 42:
                        self.assertEqual(row["status"], "not_found")
                        self.assertIsNone(row.get("mean_density"))
                        self.assertFalse(row.get("reference_eligible"))

    def test_qa_benchmark_rendering(self):
        """
        Regression test for the missing parent_conversations column.

        Invoke the actual QA rendering function while mocking only
        Streamlit's presentation calls.
        """
        with patch("companion.src.profile_ui.st") as mock_st:
            with patch(
                "companion.src.profile_ui._available_benchmark_service",
                return_value=self.benchmarks,
            ):
                for position in (10, 41, 42):
                    mock_st.reset_mock()

                    turn = self.state["turns"][position - 1]
                    render_profile_qa(self.state, turn)

                    self.assertGreaterEqual(
                        mock_st.dataframe.call_count, 2
                    )

                    frame = mock_st.dataframe.call_args.args[0]

                    self.assertEqual(len(frame), 8)
                    self.assertIn("parent_conversations", frame.columns)

                    if position == 42:
                        self.assertTrue(
                            frame["parent_conversations"].isna().all()
                        )
                        self.assertTrue(
                            frame["mean_density"].isna().all()
                        )

    def test_recommendation_integrity(self):
        """Displayed recommendations must belong to captured selections."""
        openings = self.state["recommendation_openings"]

        self.assertEqual(len(openings), 1)

        opening = next(iter(openings.values()))
        self.assertEqual(opening["position"], 0)

        records = [opening] + [
            turn["recommendation_analysis"]
            for turn in self.state["turns"]
        ]

        for record in records:
            with self.subTest(position=record["position"]):
                selected = set(record.get("selected_ids", []))
                displayed = set(record.get("displayed_ids", []))

                self.assertTrue(displayed.issubset(selected))

                if record["status"] == "ready":
                    self.assertEqual(
                        record["guidance_for_position"],
                        record["position"] + 1,
                    )

                    # The synthetic exposure policy presents every
                    # selected recommendation.
                    self.assertEqual(displayed, selected)

    def test_synthetic_workspace_isolation(self):
        """Synthetic state must remain independent of the live fixture."""
        self.assertEqual(self.live_state, self.live_before)

        self.assertNotEqual(
            self.state["conversation_id"],
            self.live_state["conversation_id"],
        )

        self.assertEqual(self.state["data_origin"], "synthetic")

    def test_no_hosted_response_attempts(self):
        """Synthetic completion must not fabricate provider activity."""
        summary = summarize_events(self.events)

        self.assertEqual(summary["response_attempts"], 0)
        self.assertEqual(summary["successful_attempts"], 0)
        self.assertEqual(summary["failed_attempts"], 0)

        for turn in self.state["turns"]:
            metadata = turn.get("response_metadata") or {}

            self.assertIsNone(metadata.get("total_tokens"))
            self.assertIsNone(metadata.get("latency_seconds"))

    def test_consolidated_research_export(self):
        """Validate serialization of actual captured analytical records."""
        exported = export_research_json(self.state, self.events)
        data = json.loads(exported)

        self.assertEqual(data["data_origin"], "synthetic")
        self.assertEqual(data["summary"]["n_completed_turns"], 42)
        self.assertEqual(len(data["turns"]), 42)
        self.assertEqual(len(data["opening_recommendations"]), 1)

        for turn in data["turns"]:
            self.assertIsNotNone(turn["steering_analysis"])
            self.assertIsNotNone(turn["dsat_analysis"])
            self.assertIsNotNone(turn["aggravation_analysis"])
            self.assertIsNotNone(turn["recommendation_analysis"])
            self.assertNotIn("user_prompt", turn)
            self.assertNotIn("assistant_response", turn)

        print(
            f"\n42-turn research export: "
            f"{len(exported.encode('utf-8')) / 1024:.3f} KiB"
        )


# ============================================================
# 3. STANDALONE TEST ENTRY POINT
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)