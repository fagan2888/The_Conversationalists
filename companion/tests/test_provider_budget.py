"""Tests for shared public inference admission controls."""

import unittest
from unittest.mock import patch

from companion.src import provider_budget as policy

from companion.src.chat_provider import (
    ChatProvider,
    ResponseMetadata,
)

from companion.src.contextual_provider import (
    reason_about_recommendations,
)

from companion.tests.test_chat_provider import (
    make_history,
    make_stream,
)

from companion.tests.test_contextual_provider import (
    make_payload,
)


class TestProviderBudget(unittest.TestCase):

    def setUp(self):

        self.budget = policy.ProviderBudget(
            per_minute=2,
            per_day=3,
            concurrent=1,
        )

        for name, value in (
            ("PUBLIC_MODE", True),
            ("INFERENCE_ENABLED", True),
            ("_BUDGET", self.budget),
        ):

            patcher = patch.object(policy, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_shared_concurrency(self):

        self.budget.acquire("chat", now=0)

        with self.assertRaises(policy.PublicRequestBlocked):
            self.budget.acquire("contextual", now=0)

        self.budget.release()

        self.budget.acquire("contextual", now=0)
        self.budget.release()

    def test_rolling_minute(self):

        for now in (0, 1):
            self.budget.acquire("chat", now=now)
            self.budget.release()

        with self.assertRaises(policy.PublicRequestBlocked):
            self.budget.acquire("chat", now=59)

        self.budget.acquire("chat", now=60)
        self.budget.release()

    def test_daily_limit_and_separate_model_budgets(self):

        for now in (0, 60, 120):
            self.budget.acquire("chat", now=now)
            self.budget.release()

        with self.assertRaises(policy.PublicRequestBlocked):
            self.budget.acquire("chat", now=180)

        self.budget.acquire("contextual", now=180)
        self.budget.release()

        self.budget.acquire("chat", now=86400)
        self.budget.release()

    def test_byte_limit(self):

        with self.assertRaises(policy.PublicRequestBlocked):

            policy.reserve_provider_request(
                "chat",
                [{"content": "é" * 5001}],
            )

    def test_research_mode_and_emergency_switch(self):

        with patch.object(policy, "PUBLIC_MODE", False):

            self.assertFalse(
                policy.reserve_provider_request("chat", [])
            )

            with patch.object(
                policy, "INFERENCE_ENABLED", False
            ):

                with self.assertRaises(
                    policy.PublicRequestBlocked
                ):

                    policy.reserve_provider_request(
                        "chat", []
                    )

    @patch(
        "companion.src.chat_provider.LLM_API_KEY",
        "test-key",
    )
    @patch("companion.src.chat_provider.Groq")
    def test_blocked_chat_never_calls_api(self, groq):

        self.budget.acquire("contextual")
        self.addCleanup(self.budget.release)

        provider = ChatProvider()
        self.addCleanup(provider.close)

        with self.assertRaises(policy.PublicRequestBlocked):

            list(
                provider.stream_response(
                    make_history(),
                    ResponseMetadata(),
                )
            )

        groq.return_value.chat.completions.create.assert_not_called()

    @patch(
        "companion.src.contextual_provider.LLM_API_KEY",
        "test-key",
    )
    @patch("companion.src.contextual_provider.Groq")
    def test_blocked_contextual_never_calls_api(self, groq):

        self.budget.acquire("chat")
        self.addCleanup(self.budget.release)

        result = reason_about_recommendations(
            make_payload()
        )

        self.assertEqual(
            result["status"],
            "public_limit",
        )

        self.assertFalse(
            result["metadata"]["requested"]
        )

        groq.assert_not_called()

    @patch(
        "companion.src.chat_provider.LLM_API_KEY",
        "test-key",
    )
    @patch("companion.src.chat_provider.Groq")
    def test_closing_stream_releases_slot(self, groq):

        groq.return_value.chat.completions.create.return_value = (
            make_stream()
        )

        provider = ChatProvider()
        self.addCleanup(provider.close)

        stream = provider.stream_response(
            make_history(),
            ResponseMetadata(),
        )

        try:

            next(stream)

            with self.assertRaises(policy.PublicRequestBlocked):
                self.budget.acquire("contextual")

        finally:
            stream.close()

        self.budget.acquire("contextual")
        self.budget.release()

    @patch(
        "companion.src.chat_provider.LLM_API_KEY",
        "test-key",
    )
    @patch("companion.src.chat_provider.Groq")
    def test_failed_request_releases_slot(self, groq):

        groq.return_value.chat.completions.create.side_effect = (
            RuntimeError()
        )

        provider = ChatProvider()
        self.addCleanup(provider.close)

        with self.assertRaises(RuntimeError):

            list(
                provider.stream_response(
                    make_history(),
                    ResponseMetadata(),
                )
            )

        self.budget.acquire("contextual")
        self.budget.release()


if __name__ == "__main__":
    unittest.main()