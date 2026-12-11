"""
Integration tests for contextual recommendation validation,
decision persistence, independent augmentation and export privacy.
"""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from companion.tests.test_contextual_recommendations import (
    make_workspace,
)
from companion.src.contextual_recommendations import (
    build_contextual_request,
)
from companion.src.contextual_service import (
    CONTEXTUAL,
    HISTORICAL,
    validate_contextual_output,
    synchronize_active_recommendations,
    export_contextual_metadata,
)
from companion.src.recommendation_service import record_display
from companion.src.augmentation_ui import (
    capture_presentation,
    prepare_submission_augmentation,
)


def historical_suggestion():
    return {
        "source": "historical",
        "candidate_id": "CTX-1",
        "tactics": ["CTX"],
        "message": "Share your actual transaction records.",
        "reason": "Relevant financial context is missing.",
    }


def generated_suggestion():
    return {
        "source": "generated",
        "candidate_id": "",
        "tactics": ["VER"],
        "message": "Ask the assistant to verify the calculation.",
        "reason": "The calculation requires verification.",
    }


def provider_result(suggestions):
    return {
        "status": "parsed",
        "model": "test-model",
        "response": {"suggestions": suggestions},
        "metadata": {
            "requested": True,
            "acknowledged": True,
        },
    }


class TestContextualIntegration(unittest.TestCase):

    def setUp(self):
        self.state, self.record = make_workspace()
        self.record["engine_version"] = "historical-test"
        self.state["turns"][-1]["recommendation_analysis"] = (
            self.record
        )
        self.payload = build_contextual_request(
            self.state,
            self.record,
        )

    def resolve(self, result):
        with patch(
            "companion.src.contextual_service."
            "synchronize_recommendations",
            return_value=self.record,
        ), patch(
            "companion.src.contextual_service."
            "reason_about_recommendations",
            return_value=result,
        ) as provider:
            presentation = synchronize_active_recommendations(
                self.state,
                CONTEXTUAL,
            )
            return presentation, provider.call_count

    def test_historical_attribution(self):
        output = validate_contextual_output(
            self.payload,
            {"suggestions": [historical_suggestion()]},
        )

        self.assertEqual(
            output[0]["source_candidate_id"], "CTX-1"
        )
        self.assertEqual(
            output[0]["historical_evidence"]["score"], 2.0
        )

    def test_generated_has_no_historical_evidence(self):
        output = validate_contextual_output(
            self.payload,
            {"suggestions": [generated_suggestion()]},
        )

        self.assertIsNone(output[0]["historical_evidence"])
        self.assertIsNone(output[0]["source_candidate_id"])

    def test_unknown_candidate_rejected(self):
        suggestion = historical_suggestion()
        suggestion["candidate_id"] = "UNKNOWN"

        with self.assertRaises(ValueError):
            validate_contextual_output(
                self.payload,
                {"suggestions": [suggestion]},
            )

    def test_misattributed_tactic_rejected(self):
        suggestion = historical_suggestion()
        suggestion["tactics"] = ["VER"]

        with self.assertRaises(ValueError):
            validate_contextual_output(
                self.payload,
                {"suggestions": [suggestion]},
            )

    def test_duplicate_suggestions_rejected(self):
        with self.assertRaises(ValueError):
            validate_contextual_output(
                self.payload,
                {
                    "suggestions": [
                        historical_suggestion(),
                        historical_suggestion(),
                    ]
                },
            )

    def test_decision_persistence_and_independence(self):
        original = deepcopy(self.record)

        result = provider_result([
            historical_suggestion(),
            generated_suggestion(),
        ])

        first, calls = self.resolve(result)
        self.assertEqual(calls, 1)

        second, calls = self.resolve(result)
        self.assertEqual(calls, 0)
        self.assertIs(first, second)

        record_display(first, first["selected_ids"])

        self.assertEqual(len(first["displayed_ids"]), 2)
        self.assertEqual(self.record, original)

    def test_valid_suppression(self):
        result, calls = self.resolve(provider_result([]))

        self.assertEqual(calls, 1)
        self.assertEqual(result["messages"], [])
        self.assertEqual(result["selected_ids"], [])

        self.assertEqual(
            self.state["turns"][-1]["contextual_analysis"]["status"],
            "suppressed",
        )

        second, calls = self.resolve(provider_result([]))

        self.assertEqual(calls, 0)
        self.assertEqual(second["messages"], [])

    def test_failure_fallback_is_cached(self):
        failure = {"status": "request_failed"}

        result, calls = self.resolve(failure)
        self.assertIs(result, self.record)
        self.assertEqual(calls, 1)

        result, calls = self.resolve(failure)
        self.assertIs(result, self.record)
        self.assertEqual(calls, 0)

    def test_independent_augmentation_controls(self):
        record, _ = self.resolve(
            provider_result([historical_suggestion()])
        )

        record_display(record, record["selected_ids"])

        presentation = capture_presentation(
            self.state,
            record,
            "Desktop",
            CONTEXTUAL,
        )

        advisory = prepare_submission_augmentation(
            self.state,
            mode="advisory",
            layout_mode="Desktop",
            presentation=presentation,
            intelligence=CONTEXTUAL,
        )

        self.assertEqual(advisory["instruction"], "")

        augmented = prepare_submission_augmentation(
            self.state,
            mode="augmented",
            layout_mode="Desktop",
            presentation=presentation,
            intelligence=CONTEXTUAL,
        )

        self.assertEqual(augmented["status"], "prepared")
        self.assertIn(
            "Share your actual transaction records.",
            augmented["instruction"],
        )

        # Switching modes cannot reuse a stale presentation.
        historical = prepare_submission_augmentation(
            self.state,
            mode="augmented",
            layout_mode="Desktop",
            presentation=presentation,
            intelligence=HISTORICAL,
        )

        self.assertEqual(historical["instruction"], "")

    def test_contextual_metadata_privacy(self):
        self.resolve(
            provider_result([historical_suggestion()])
        )

        metadata = export_contextual_metadata(
            self.state["turns"][-1]
        )

        exported = json.dumps(metadata)

        self.assertIn("CTX-1", exported)
        self.assertNotIn(
            "Share your actual transaction records.",
            exported,
        )
        self.assertNotIn(
            "Relevant financial context is missing.",
            exported,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
