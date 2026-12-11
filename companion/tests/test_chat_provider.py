"""
Regression tests for conversational inference and context management.

All hosted requests are mocked. No API credentials or network
access are required.
"""

import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from companion.src.chat_provider import (
    ChatProvider,
    ResponseMetadata,
    build_bounded_history,
    content_bytes,
)
from companion.src.conversation_state import (
    create_conversation,
    submit_prompt,
    complete_turn,
)
from companion.src.research_export import (
    build_diagnostic_export,
    build_research_export,
)


# ============================================================
# 1. CONTROLLED PROVIDER FIXTURES
# ============================================================

def make_history():
    """Construct one previous exchange and a current user prompt."""
    return [
        {"role": "user", "content": "Earlier request."},
        {"role": "assistant", "content": "Earlier response."},
        {"role": "user", "content": "Current request."},
    ]


def make_stream():
    """Return a repeatable mocked successful response stream."""
    stream = MagicMock()

    stream.__iter__.return_value = [
        SimpleNamespace(
            model="test-model",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(
                        content="Mock assistant response."
                    ),
                ),
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            ),
        ),
    ]

    return stream


# ============================================================
# 2. CONVERSATIONAL PROVIDER TESTS
# ============================================================

class TestChatProviderAugmentation(unittest.TestCase):

    def setUp(self):
        key_patch = patch(
            "companion.src.chat_provider.LLM_API_KEY",
            "test-api-key",
        )
        groq_patch = patch(
            "companion.src.chat_provider.Groq"
        )
        prompt_patch = patch(
            "companion.src.chat_provider.SYSTEM_PROMPT",
            "Base system instruction.",
        )

        self.addCleanup(key_patch.stop)
        self.addCleanup(groq_patch.stop)
        self.addCleanup(prompt_patch.stop)

        key_patch.start()
        self.mock_groq = groq_patch.start()
        prompt_patch.start()

        self.client = self.mock_groq.return_value
        self.create = self.client.chat.completions.create
        self.stream = make_stream()
        self.create.return_value = self.stream

        self.provider = ChatProvider()
        self.addCleanup(self.provider.close)

    def generate(self, history, instruction=""):
        """Execute mocked streaming inference."""
        metadata = ResponseMetadata()

        response = "".join(
            self.provider.stream_response(
                history,
                metadata,
                augmentation_instruction=instruction,
            )
        )

        self.assertEqual(response, "Mock assistant response.")

        return metadata

    def test_advisory_request_unchanged(self):
        """Advisory mode preserves the original system instruction."""
        history = make_history()
        metadata = self.generate(history)

        arguments = self.create.call_args.kwargs

        self.assertEqual(
            arguments["messages"][0]["content"],
            "Base system instruction.",
        )

        self.assertEqual(arguments["messages"][1:], history)
        self.assertFalse(metadata.augmentation_requested)
        self.assertFalse(metadata.augmentation_acknowledged)
        self.assertEqual(metadata.augmentation_instruction_bytes, 0)
        self.assertTrue(self.provider.request_acknowledged)
        self.assertEqual(metadata.total_tokens, 120)

        self.create.assert_called_once()
        self.stream.close.assert_called_once()

    def test_augmentation_counts_toward_context_budget(self):
        """Augmentation consumes space within the existing budget."""
        history = make_history()
        history[1]["content"] = "a" * 650
        original = deepcopy(history)

        with patch(
            "companion.src.chat_provider.MAX_CONTEXT_BYTES",
            800,
        ):
            advisory = self.generate(history)
            augmented = self.generate(
                history,
                instruction="x" * 300,
            )

        self.assertFalse(advisory.context_reduced)
        self.assertTrue(augmented.context_reduced)

        # Retain a bounded exchange instead of discarding it.
        self.assertEqual(augmented.transmitted_history_messages, 3)
        self.assertEqual(augmented.omitted_history_messages, 0)
        self.assertEqual(augmented.truncated_history_messages, 1)

        self.assertLessEqual(
            augmented.transmitted_content_bytes,
            800,
        )

        self.assertEqual(history, original)

    def test_augmentation_is_request_scoped(self):
        """Never persist augmentation in ordinary message history."""
        history = make_history()
        original = deepcopy(history)

        instruction = "Invite the user to share relevant context."

        metadata = self.generate(history, instruction)

        arguments = self.create.call_args.kwargs

        self.assertEqual(
            arguments["messages"][0]["content"],
            "Base system instruction.\n\n" + instruction,
        )

        self.assertTrue(metadata.augmentation_requested)
        self.assertTrue(metadata.augmentation_acknowledged)

        self.assertEqual(
            metadata.augmentation_instruction_bytes,
            content_bytes(instruction),
        )

        self.generate(history)

        arguments = self.create.call_args.kwargs

        self.assertEqual(
            arguments["messages"][0]["content"],
            "Base system instruction.",
        )

        self.assertEqual(history, original)

    def test_failed_augmented_request(self):
        """Failed requests must not fabricate acknowledgement."""
        self.create.side_effect = RuntimeError(
            "Controlled provider failure."
        )

        metadata = ResponseMetadata()

        with self.assertRaises(RuntimeError):
            list(
                self.provider.stream_response(
                    make_history(),
                    metadata,
                    augmentation_instruction="Test guidance.",
                )
            )

        self.assertTrue(metadata.augmentation_requested)
        self.assertFalse(metadata.augmentation_acknowledged)
        self.assertFalse(self.provider.request_acknowledged)
        self.assertIsNotNone(metadata.latency_seconds)

        # Failed request parameters remain available for diagnosis.
        self.assertEqual(
            self.provider.request_snapshot,
            self.create.call_args.kwargs,
        )

    def test_oversized_current_prompt_preserved(self):
        """Never truncate the current user prompt to fit the budget."""
        history = make_history()
        history[-1]["content"] = "Current prompt " * 100

        with patch(
            "companion.src.chat_provider.MAX_CONTEXT_BYTES",
            128,
        ):
            metadata = self.generate(
                history,
                instruction="Test guidance.",
            )

        arguments = self.create.call_args.kwargs

        self.assertEqual(
            arguments["messages"][-1],
            history[-1],
        )

        self.assertEqual(metadata.transmitted_history_messages, 1)
        self.assertTrue(metadata.context_budget_exceeded)

    def test_exact_request_snapshot(self):
        """Capture independent request parameters without credentials."""
        history = make_history()

        self.generate(history, instruction="Test guidance.")

        arguments = self.create.call_args.kwargs
        captured = self.provider.request_snapshot

        self.assertEqual(captured, arguments)

        # Changes to other representations cannot alter the snapshot.
        original = deepcopy(captured)

        history[-1]["content"] = "Modified prompt."
        arguments["messages"][0]["content"] = "Modified system."

        self.assertEqual(captured, original)

        self.assertNotIn(
            "test-api-key",
            json.dumps(captured),
        )


# ============================================================
# 3. BOUNDED HISTORY TESTS
# ============================================================

class TestBoundedHistory(unittest.TestCase):

    def test_recent_exchange_priority(self):
        """Retain the most recent exchange before older history."""
        history = [
            {"role": "user", "content": "Old question."},
            {"role": "assistant", "content": "Old answer."},
            {"role": "user", "content": "Recent question."},
            {"role": "assistant", "content": "Recent " * 200},
            {"role": "user", "content": "Current question."},
        ]

        original = deepcopy(history)
        system = "System instruction."

        with patch(
            "companion.src.chat_provider.MAX_CONTEXT_BYTES",
            800,
        ):
            bounded, truncated = build_bounded_history(
                history,
                system,
            )

        self.assertEqual(len(bounded), 3)
        self.assertEqual(bounded[0], history[2])
        self.assertEqual(bounded[-1], history[-1])
        self.assertEqual(truncated, 1)

        self.assertLessEqual(
            content_bytes(system)
            + sum(
                content_bytes(message["content"])
                for message in bounded
            ),
            800,
        )

        self.assertEqual(history, original)

    def test_full_exchanges_preserved_in_order(self):
        """Retain complete exchanges within the configured window."""
        history = []

        for position in range(1, 4):
            history.extend([
                {
                    "role": "user",
                    "content": f"Question {position}.",
                },
                {
                    "role": "assistant",
                    "content": f"Response {position}.",
                },
            ])

        history.append({
            "role": "user",
            "content": "Current question.",
        })

        with patch(
            "companion.src.chat_provider.MAX_CONTEXT_EXCHANGES",
            2,
        ), patch(
            "companion.src.chat_provider.MAX_CONTEXT_BYTES",
            2000,
        ):
            bounded, truncated = build_bounded_history(
                history,
                "System instruction.",
            )

        self.assertEqual(bounded, history[-5:])
        self.assertEqual(truncated, 0)

    def test_utf8_excerpt_integrity(self):
        """Preserve valid Unicode and message boundaries."""
        history = [
            {
                "role": "user",
                "content": "Question " + "界" * 500 + " End.",
            },
            {
                "role": "assistant",
                "content": "Answer " + "界" * 1000 + " End.",
            },
            {
                "role": "user",
                "content": "Current prompt.",
            },
        ]

        original = deepcopy(history)

        with patch(
            "companion.src.chat_provider.MAX_CONTEXT_BYTES",
            600,
        ):
            bounded, truncated = build_bounded_history(
                history,
                "System.",
            )

        self.assertEqual(truncated, 2)
        self.assertEqual(len(bounded), 3)

        self.assertTrue(
            bounded[0]["content"].startswith("Question")
        )
        self.assertTrue(
            bounded[1]["content"].startswith("Answer")
        )
        self.assertTrue(
            bounded[0]["content"].endswith(" End.")
        )
        self.assertTrue(
            bounded[1]["content"].endswith(" End.")
        )

        self.assertLessEqual(
            content_bytes("System.")
            + sum(
                content_bytes(message["content"])
                for message in bounded
            ),
            600,
        )

        self.assertEqual(history, original)


# ============================================================
# 4. REQUEST DIAGNOSTIC PRIVACY
# ============================================================

class TestChatRequestExport(unittest.TestCase):

    def test_full_request_capture_and_metadata_privacy(self):
        """Include raw requests only in full diagnostic exports."""
        state = create_conversation("chat-request-test")

        turn = submit_prompt(state, "Original user prompt.")
        complete_turn(turn, "Original assistant response.", {})

        sentinel = "PRIVATE-REQUEST-SENTINEL"

        attempts = [{
            "response_attempt_number": 1,
            "turn_status": "complete",
            "request": {
                "model": "test-model",
                "messages": [{
                    "role": "system",
                    "content": sentinel,
                }],
            },
            "acknowledged": True,
            "finish_reason": "stop",
        }]

        turn["chat_request_attempts"] = deepcopy(attempts)

        diagnostic = build_diagnostic_export(state, [])
        research = build_research_export(state, [])

        self.assertEqual(
            diagnostic["turns"][0]["chat_request_attempts"],
            attempts,
        )

        self.assertIn(sentinel, json.dumps(diagnostic))
        self.assertNotIn(sentinel, json.dumps(research))
        self.assertNotIn(
            "chat_request_attempts",
            research["turns"][0],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)