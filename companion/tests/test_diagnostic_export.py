"""
Regression tests for explicitly requested full diagnostic exports.
"""

import json
import unittest

from companion.src.conversation_state import (
    create_conversation,
    submit_prompt,
    complete_turn,
)
from companion.src.research_export import (
    export_research_json,
    export_diagnostic_json,
)


class TestDiagnosticExport(unittest.TestCase):

    def make_state(self):
        state = create_conversation("diagnostic-test-session")

        turn = submit_prompt(state, "PRIVATE_PROMPT")

        complete_turn(
            turn,
            "PRIVATE_RESPONSE",
            {"model": "test-model"},
        )

        turn["augmentation_analysis"] = {
            "instruction": "PRIVATE_INSTRUCTION",
        }

        turn["steering_analysis"] = {
            "context_snapshot": {
                "history_text": "PRIVATE_CLASSIFIER_CONTEXT",
            },
        }

        return state

    def test_full_conversation_export(self):
        """Retain original text and exact captured instructions."""
        state = self.make_state()

        exported = json.loads(
            export_diagnostic_json(state, [])
        )

        self.assertEqual(
            exported["privacy_mode"],
            "full_conversation",
        )

        turn = exported["turns"][0]

        self.assertEqual(
            turn["user_prompt"],
            "PRIVATE_PROMPT",
        )

        self.assertEqual(
            turn["assistant_response"],
            "PRIVATE_RESPONSE",
        )

        self.assertEqual(
            turn["augmentation_analysis"]["instruction"],
            "PRIVATE_INSTRUCTION",
        )

        self.assertEqual(
            turn["steering_analysis"]["context_snapshot"][
                "history_text"
            ],
            "PRIVATE_CLASSIFIER_CONTEXT",
        )

    def test_metadata_export_remains_restricted(self):
        """Preserve the existing metadata-only privacy contract."""
        state = self.make_state()

        exported = export_research_json(state, [])

        for sentinel in (
            "PRIVATE_PROMPT",
            "PRIVATE_RESPONSE",
            "PRIVATE_INSTRUCTION",
            "PRIVATE_CLASSIFIER_CONTEXT",
        ):
            self.assertNotIn(sentinel, exported)

    def test_future_contextual_records(self):
        """Include future contextual analysis in full diagnostics."""
        state = self.make_state()

        state["turns"][0]["contextual_analysis"] = {
            "request": {
                "context": "PRIVATE_CONTEXTUAL_INPUT",
            },
            "response": {
                "message": "PERSONALIZED_SUGGESTION",
            },
        }

        exported = json.loads(
            export_diagnostic_json(state, [])
        )

        analysis = exported["turns"][0]["contextual_analysis"]

        self.assertEqual(
            analysis["request"]["context"],
            "PRIVATE_CONTEXTUAL_INPUT",
        )

        self.assertEqual(
            analysis["response"]["message"],
            "PERSONALIZED_SUGGESTION",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)