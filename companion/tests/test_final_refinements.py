"""
Regression tests for final recommendation presentation and
sanitized provider diagnostics.

Validate taxonomy mapping, historical fallback identification
and privacy-preserving error extraction without hosted inference.
"""

import json
import unittest
from types import SimpleNamespace

from companion.src.recommendation_ui import (
    recommendation_tactic_labels,
    is_historical_fallback,
)

from companion.src.contextual_provider import (
    provider_error_details,
)

from unittest.mock import patch

from companion.src.recommendation_ui import render_mobile_guidance

# ============================================================
# 1. RECOMMENDATION PRESENTATION TESTS
# ============================================================

class TestRecommendationPresentation(unittest.TestCase):

    def test_opening_taxonomy_mapping(self):
        """Opening patterns resolve to canonical taxonomy IDs."""
        message = {
            "role": "opening",
            "pattern": "GOAL + CTX + REQ",
        }

        self.assertEqual(
            recommendation_tactic_labels(message),
            [
                "goal_specification",
                "context_provision",
                "requirements_constraints",
            ],
        )

    def test_adaptive_taxonomy_mapping(self):
        """Adaptive labels remain ordered, valid and distinct."""
        message = {
            "role": "primary",
            "source": "generated",
            "target_tactics": [
                "CLA",
                "REV",
                "CLA",
                "UNKNOWN",
            ],
        }

        self.assertEqual(
            recommendation_tactic_labels(message),
            [
                "clarification_elaboration",
                "correction_revision",
            ],
        )

    def test_actual_historical_fallback(self):
        """Identify fallback for the correct task and position."""
        record = {
            "task_id": "task-1",
            "position": 8,
            "status": "ready",
        }

        turn = {
            "task_id": "task-1",
            "task_position": 8,
            "contextual_analysis": {
                "status": "fallback",
            },
        }

        self.assertTrue(
            is_historical_fallback(
                record,
                "contextual",
                turn,
            )
        )

    def test_no_false_fallback(self):
        """Do not mislabel intentional or unrelated guidance."""
        record = {
            "task_id": "task-1",
            "position": 8,
            "status": "ready",
        }

        turn = {
            "task_id": "task-1",
            "task_position": 8,
            "contextual_analysis": {
                "status": "fallback",
            },
        }

        cases = [
            (
                "Intentional historical selection",
                record,
                "historical",
                turn,
            ),
            (
                "Opening guidance",
                {**record, "position": 0},
                "contextual",
                turn,
            ),
            (
                "Different task",
                {**record, "task_id": "task-2"},
                "contextual",
                turn,
            ),
            (
                "Different position",
                {**record, "position": 7},
                "contextual",
                turn,
            ),
            (
                "Contextual guidance",
                {
                    **record,
                    "guidance_source": "contextual",
                },
                "contextual",
                turn,
            ),
            (
                "Valid suppression",
                record,
                "contextual",
                {
                    **turn,
                    "contextual_analysis": {
                        "status": "suppressed",
                    },
                },
            ),
            (
                "No contextual analysis",
                record,
                "contextual",
                {
                    **turn,
                    "contextual_analysis": None,
                },
            ),
        ]

        for name, candidate, mode, current_turn in cases:
            with self.subTest(case=name):
                self.assertFalse(
                    is_historical_fallback(
                        candidate,
                        mode,
                        current_turn,
                    )
                )

    def test_mobile_rendering_contract(self):
        """Render both visible recommendations using shared cards."""
        record = {
            "status": "ready",
            "messages": [
                {"recommendation_id": "REC-1"},
                {"recommendation_id": "REC-2"},
            ],
        }

        state = {}

        with patch(
            "companion.src.recommendation_ui.render_guidance_source"
        ) as source, patch(
            "companion.src.recommendation_ui.render_recommendation_card"
        ) as render, patch(
            "companion.src.recommendation_ui.record_display"
        ) as exposure:

            result = render_mobile_guidance(
                record,
                state=state,
                intelligence="contextual",
            )

        self.assertIs(result, record)

        source.assert_called_once_with(
            record,
            state,
            "contextual",
        )

        self.assertEqual(render.call_count, 2)
        self.assertEqual(exposure.call_count, 2)

# ============================================================
# 2. SANITIZED PROVIDER DIAGNOSTICS
# ============================================================

class TestSanitizedProviderDiagnostics(unittest.TestCase):

    def test_structured_output_error(self):
        """Recognize an approved structured-output error code."""
        exc = SimpleNamespace(
            status_code=400,
            body={
                "error": {
                    "code": "json_validate_failed",
                    "message": "Private provider message.",
                    "failed_generation": "Private generated content.",
                },
            },
        )

        details = provider_error_details(exc)

        self.assertEqual(
            details["error_code"],
            "json_validate_failed",
        )

        self.assertEqual(
            details["error_category"],
            "structured_output_validation",
        )

        serialized = json.dumps(details)

        self.assertNotIn(
            "Private provider message.",
            serialized,
        )

        self.assertNotIn(
            "Private generated content.",
            serialized,
        )

    def test_unknown_error_code_redacted(self):
        """Never retain arbitrary strings from provider bodies."""
        sentinel = "PRIVATE-CONVERSATION-SENTINEL"

        exc = SimpleNamespace(
            status_code=400,
            body={
                "error": {
                    "code": sentinel,
                    "message": sentinel,
                },
            },
        )

        details = provider_error_details(exc)

        self.assertIsNone(details["error_code"])

        self.assertEqual(
            details["error_category"],
            "invalid_request",
        )

        self.assertNotIn(
            sentinel,
            json.dumps(details),
        )

    def test_operational_error_categories(self):
        """Retain useful categories without raw error text."""
        cases = {
            401: "authentication_or_permission",
            403: "authentication_or_permission",
            404: "resource_unavailable",
            413: "request_too_large",
            422: "request_validation",
            429: "rate_limit",
            500: "provider_server_error",
            503: "provider_server_error",
        }

        for status, expected in cases.items():
            with self.subTest(status=status):
                exc = SimpleNamespace(
                    status_code=status,
                    body=None,
                )

                details = provider_error_details(exc)

                self.assertEqual(
                    details["error_category"],
                    expected,
                )

                self.assertIsNone(details["error_code"])


if __name__ == "__main__":
    unittest.main(verbosity=2)