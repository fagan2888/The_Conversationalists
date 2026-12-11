"""
Mocked regression tests for the contextual LLM provider.

No hosted inference or API credentials are required.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from companion.src.contextual_provider import (
    CONTEXTUAL_MODEL,
    CONTEXTUAL_COMPLETION_TOKENS,
    reason_about_recommendations,
    build_reasoning_view,
)


def make_payload():
    return {
        "version": "1.0.0",
        "position": 1,
        "guidance_for_position": 2,
        "context": [{
            "position": 1,
            "user": "Help me prepare a balance sheet.",
            "assistant": "List your assets and liabilities.",
            "user_truncated": False,
            "assistant_truncated": False,
        }],
        "omitted_exchanges": 0,
        "eligible_candidate_count": 1,
        "candidates": [{
            "id": "IND-CTX-INTRO",
            "tactics": ["CTX"],
            "message": "Share relevant background.",
            "baseline_role": "primary",
            "primary_eligible": True,
            "score": 2.0,
            "score_type": "primary",
            "rule_id": "BM-CTX-INTRO",
            "mechanism": "Benchmark Deviation",
            "evidence": "Corroborated",
        }],
    }


def make_completion(content, finish_reason="stop"):
    return SimpleNamespace(
        model=CONTEXTUAL_MODEL,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            ),
        ],
        usage=SimpleNamespace(
            prompt_tokens=450,
            completion_tokens=90,
            total_tokens=540,
        ),
    )


@patch("companion.src.contextual_provider.LLM_API_KEY", "test-api-key")
@patch("companion.src.contextual_provider.Groq")
class TestContextualProvider(unittest.TestCase):

    def test_structured_recommendation_request(self, mock_groq):
        """Verify bounded inference and complete request provenance."""
        output = {
            "suggestions": [{
                "source": "historical",
                "candidate_id": "IND-CTX-INTRO",
                "tactics": ["CTX"],
                "message": "Share your asset balances.",
                "reason": "Asset amounts are missing.",
            }],
        }

        client = mock_groq.return_value
        create = client.chat.completions.create
        create.return_value = make_completion(json.dumps(output))

        payload = make_payload()
        result = reason_about_recommendations(payload)

        self.assertEqual(result["status"], "parsed")
        self.assertEqual(result["response"], output)
        self.assertTrue(result["metadata"]["requested"])
        self.assertTrue(result["metadata"]["acknowledged"])
        self.assertEqual(result["metadata"]["total_tokens"], 540)

        # Complete historical payload must remain available.
        self.assertEqual(result["request"]["payload"], payload)

        create.assert_called_once()
        client.close.assert_called_once()

        arguments = create.call_args.kwargs

        self.assertEqual(arguments["model"], CONTEXTUAL_MODEL)
        self.assertEqual(
            arguments["max_completion_tokens"],
            CONTEXTUAL_COMPLETION_TOKENS,
        )
        self.assertTrue(
            arguments["response_format"]["json_schema"]["strict"]
        )
        self.assertFalse(arguments["stream"])

        # The hosted model receives only the compact reasoning view.
        self.assertEqual(
            json.loads(arguments["messages"][1]["content"]),
            build_reasoning_view(payload),
        )

        # Diagnostic messages must match the actual request.
        self.assertEqual(
            result["request"]["messages"],
            arguments["messages"],
        )

        self.assertEqual(
            result["metadata"]["reasoning_payload_bytes"],
            len(arguments["messages"][1]["content"].encode("utf-8")),
        )

        self.assertLess(
            result["metadata"]["reasoning_payload_bytes"],
            result["metadata"]["payload_bytes"],
        )

        self.assertEqual(
            mock_groq.call_args.kwargs["max_retries"],
            0,
        )

        self.assertNotIn("test-api-key", json.dumps(result))

    def test_valid_suppression(self, mock_groq):
        create = mock_groq.return_value.chat.completions.create
        create.return_value = make_completion('{"suggestions":[]}')

        result = reason_about_recommendations(make_payload())

        self.assertEqual(result["status"], "parsed")
        self.assertEqual(result["response"]["suggestions"], [])

    def test_oversized_request(self, mock_groq):
        payload = make_payload()
        payload["context"][0]["user"] = "x" * 10000

        result = reason_about_recommendations(payload)

        self.assertEqual(result["status"], "budget_exceeded")
        self.assertFalse(result["metadata"]["requested"])
        mock_groq.assert_not_called()

    def test_not_applicable(self, mock_groq):
        result = reason_about_recommendations(None)

        self.assertEqual(result["status"], "not_applicable")
        mock_groq.assert_not_called()

    def test_provider_failure(self, mock_groq):
        client = mock_groq.return_value
        client.chat.completions.create.side_effect = RuntimeError(
            "Controlled provider failure"
        )

        result = reason_about_recommendations(make_payload())

        self.assertEqual(result["status"], "request_failed")
        self.assertTrue(result["metadata"]["requested"])
        self.assertFalse(result["metadata"]["acknowledged"])
        self.assertIsNone(result["response"])
        client.close.assert_called_once()

    def test_truncated_response(self, mock_groq):
        create = mock_groq.return_value.chat.completions.create
        create.return_value = make_completion(
            '{"suggestions":[]}',
            finish_reason="length",
        )

        result = reason_about_recommendations(make_payload())

        self.assertEqual(result["status"], "incomplete_response")
        self.assertIsNone(result["response"])

    def test_invalid_json(self, mock_groq):
        create = mock_groq.return_value.chat.completions.create
        create.return_value = make_completion("Invalid JSON")

        result = reason_about_recommendations(make_payload())

        self.assertEqual(result["status"], "invalid_json")
        self.assertEqual(result["raw_response"], "Invalid JSON")

    def test_excessive_suggestions(self, mock_groq):
        create = mock_groq.return_value.chat.completions.create
        create.return_value = make_completion(
            '{"suggestions":[{},{},{}]}'
        )

        result = reason_about_recommendations(make_payload())

        self.assertEqual(result["status"], "invalid_output")
        self.assertIsNone(result["response"])

# ============================================================
# 3. COMPACT REASONING VIEW TESTS
# ============================================================

class TestContextualReasoningView(unittest.TestCase):
    """Validate inference compression and evidence preservation."""

    def test_candidate_and_context_preservation(self):
        """Retain every reasoning-relevant candidate field."""
        payload = make_payload()
        view = build_reasoning_view(payload)

        self.assertEqual(view["context"], payload["context"])
        self.assertEqual(
            view["omitted_exchanges"],
            payload["omitted_exchanges"],
        )

        self.assertEqual(
            len(view["candidates"]),
            len(payload["candidates"]),
        )

        for original, projected in zip(
            payload["candidates"],
            view["candidates"],
        ):
            for field in (
                "id",
                "tactics",
                "message",
                "score",
                "score_type",
                "mechanism",
                "evidence",
            ):
                self.assertEqual(
                    projected[field],
                    original[field],
                )

            self.assertEqual(
                projected["baseline_role"],
                original["baseline_role"],
            )

            self.assertNotIn("rule_id", projected)
            self.assertNotIn("primary_eligible", projected)

        self.assertNotIn("version", view)
        self.assertNotIn("eligible_candidate_count", view)

    def test_alternative_score_semantics(self):
        """Preserve alternative-only historical evidence."""
        payload = make_payload()
        candidate = payload["candidates"][0]

        candidate["primary_eligible"] = False
        candidate["score_type"] = "supporting"
        candidate["score"] = 3.25
        candidate["baseline_role"] = None

        view = build_reasoning_view(payload)
        projected = view["candidates"][0]

        self.assertEqual(projected["score_type"], "supporting")
        self.assertEqual(projected["score"], 3.25)
        self.assertNotIn("baseline_role", projected)

    def test_source_independence(self):
        """Inference-view changes must not alter source provenance."""
        payload = make_payload()
        original = json.dumps(payload, sort_keys=True)

        view = build_reasoning_view(payload)

        view["context"][0]["user"] = "Modified context."
        view["candidates"][0]["tactics"].append("VER")
        view["candidates"][0]["score"] = 999

        self.assertEqual(
            json.dumps(payload, sort_keys=True),
            original,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
