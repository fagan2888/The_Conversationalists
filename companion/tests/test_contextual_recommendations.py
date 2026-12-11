"""
Regression tests for contextual reasoning request construction.

No hosted inference or frozen model loading is required.
"""

import unittest
from copy import deepcopy

from companion.src.conversation_state import (
    create_conversation,
    start_new_task,
    submit_prompt,
    complete_turn,
)
from companion.src.contextual_recommendations import (
    MAX_PAYLOAD_BYTES,
    MAX_CONTEXTUAL_CANDIDATES,
    bounded_text,
    build_recent_context,
    build_candidate_pool,
    build_contextual_request,
    payload_size,
)


# ============================================================
# 1. CONTROLLED FIXTURES
# ============================================================

def make_candidate(
    candidate_id,
    tactics,
    score,
    primary_eligible=True,
):
    """Create a controlled historical candidate."""
    rule_id = f"RULE-{candidate_id}"

    return {
        "recommendation_id": candidate_id,
        "recommendation": (
            f"Consider using {' + '.join(tactics)} "
            "to guide the conversation."
        ),
        "target_tactics": tactics,
        "primary_eligible": primary_eligible,
        "best_primary_rule_id": (
            rule_id if primary_eligible else None
        ),
        "best_primary_score": (
            score if primary_eligible else None
        ),
        "best_supporting_rule_id": rule_id,
        "best_supporting_score": score,
        "rule_details": {
            rule_id: {
                "mechanism": "Benchmark Deviation",
                "evidence_qualification": "Corroborated",
            }
        },
    }


def make_workspace(n_turns=3):
    """Construct a completed conversation and historical decision."""
    state = create_conversation("contextual-test-session")

    for position in range(1, n_turns + 1):
        turn = submit_prompt(
            state,
            f"User prompt at position {position}.",
        )

        complete_turn(
            turn,
            f"Assistant response at position {position}.",
            {},
        )

    specifications = [
        ("CTX-1", ["CTX"], 2.0, True),
        ("CLA-1", ["CLA"], 1.5, True),
        ("CTX-2", ["CTX"], 3.0, True),
        ("GOAL-1", ["GOAL"], 1.0, True),
        ("REQ-1", ["REQ"], 0.9, True),
        ("APX-1", ["APX"], 0.8, True),
        ("CTM-1", ["CTM"], 0.7, True),
        ("COMBINED-1", ["CTX", "REQ"], 2.5, False),
    ]

    candidates = {
        candidate_id: make_candidate(
            candidate_id,
            tactics,
            score,
            primary,
        )
        for candidate_id, tactics, score, primary
        in specifications
    }

    record = {
        "status": "ready",
        "task_id": state["task_id"],
        "position": n_turns,
        "guidance_for_position": n_turns + 1,
        "selected_ids": ["CTX-1", "CLA-1"],
        "messages": [
            {
                "recommendation_id": "CTX-1",
                "role": "primary",
            },
            {
                "recommendation_id": "CLA-1",
                "role": "supplementary",
            },
        ],
        "decision": {
            "candidates": candidates,
        },
    }

    return state, record


# ============================================================
# 2. CONTEXTUAL REQUEST TESTS
# ============================================================

class TestContextualRecommendations(unittest.TestCase):

    def test_utf8_text_budget(self):
        """Truncate Unicode text without corrupting characters."""
        text = "Beginning " + "界" * 500 + " Ending"

        result, truncated = bounded_text(text, 100)

        self.assertTrue(truncated)
        self.assertLessEqual(len(result.encode("utf-8")), 100)
        self.assertTrue(result.startswith("Beginning"))
        self.assertTrue(result.endswith("Ending"))

    def test_recent_context(self):
        """Retain the two most recent completed exchanges."""
        state, _ = make_workspace()

        context = build_recent_context(state)

        self.assertEqual(
            [item["position"] for item in context],
            [2, 3],
        )

        self.assertEqual(
            context[-1]["user"],
            "User prompt at position 3.",
        )

    def test_candidate_baseline_and_diversity(self):
        """Retain baseline selections and diverse alternatives."""
        _, record = make_workspace()

        pool = build_candidate_pool(record)

        self.assertEqual(
            [candidate["id"] for candidate in pool[:2]],
            ["CTX-1", "CLA-1"],
        )

        self.assertEqual(
            len(pool),
            MAX_CONTEXTUAL_CANDIDATES,
        )

        self.assertNotIn(
            "CTX-2",
            [candidate["id"] for candidate in pool],
        )

    def test_alternative_evidence_semantics(self):
        """Do not treat alternative support as primary evidence."""
        _, record = make_workspace()

        record["decision"]["candidates"] = {
            key: value
            for key, value in
            record["decision"]["candidates"].items()
            if key in ("CTX-1", "CLA-1", "COMBINED-1")
        }

        pool = build_candidate_pool(record)

        alternative = next(
            candidate
            for candidate in pool
            if candidate["id"] == "COMBINED-1"
        )

        self.assertFalse(alternative["primary_eligible"])
        self.assertEqual(alternative["score_type"], "supporting")
        self.assertEqual(alternative["score"], 2.5)

    def test_request_budget_and_source_independence(self):
        """Enforce payload budget without mutating stored records."""
        state, record = make_workspace()

        state["turns"][-1]["user_prompt"] = "User " * 2000
        state["turns"][-1]["assistant_response"] = (
            "Assistant " * 3000
        )

        original_state = deepcopy(state)
        original_record = deepcopy(record)

        payload = build_contextual_request(state, record)

        self.assertIsNotNone(payload)
        self.assertLessEqual(
            payload_size(payload),
            MAX_PAYLOAD_BYTES,
        )

        self.assertTrue(
            payload["context"][-1]["user_truncated"]
        )

        self.assertTrue(
            payload["context"][-1]["assistant_truncated"]
        )

        self.assertEqual(state, original_state)
        self.assertEqual(record, original_record)

    def test_task_boundary(self):
        """Reject recommendations from an earlier analytical task."""
        state, record = make_workspace()

        start_new_task(state)

        self.assertEqual(build_recent_context(state), [])
        self.assertIsNone(
            build_contextual_request(state, record)
        )

    def test_unresolved_turn(self):
        """Do not reason over an incomplete conversational exchange."""
        state, record = make_workspace()

        submit_prompt(state, "Unresolved user prompt.")

        self.assertIsNone(
            build_contextual_request(state, record)
        )

    def test_stale_recommendation(self):
        """Reject historical decisions targeting an earlier turn."""
        state, record = make_workspace()

        record["guidance_for_position"] = 2

        self.assertIsNone(
            build_contextual_request(state, record)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)