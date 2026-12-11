"""
Regression tests for request-scoped steering augmentation.

Use mocked Groq streams to verify actual request construction,
context budgeting, instruction isolation and failure metadata.

No API credentials, network requests or fitted analytical
models are required by these tests.
"""

import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from companion.src import chat_provider

from companion.src.chat_provider import (
    ChatProvider,
    ResponseMetadata,
)

from companion.src.prompt_augmentation import (
    assemble_grouped_instruction,
)


# ============================================================
# 1. CONTROLLED PROVIDER FIXTURES
# ============================================================

def make_provider():
    """Construct a provider without initializing a real API client."""
    provider = ChatProvider.__new__(ChatProvider)

    provider.client = MagicMock()

    chunk = SimpleNamespace(
        model="mock-conversational-model",
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                delta=SimpleNamespace(
                    content="Mock assistant response."
                ),
            )
        ],
    )

    stream = MagicMock()

    # Supply an independent iterator for each simulated request.
    stream.__iter__.side_effect = lambda: iter([chunk])

    provider.client.chat.completions.create.return_value = stream

    return provider, stream


def make_history():
    """Construct original conversation history."""
    return [
        {
            "role": "user",
            "content": "Help me compare analytical approaches.",
        },
        {
            "role": "assistant",
            "content": "We could use clustering or regression.",
        },
        {
            "role": "user",
            "content": "Tell me more about clustering.",
        },
    ]


def request_messages(provider):
    """Retrieve the actual simulated provider request."""
    return (
        provider.client.chat.completions.create
        .call_args.kwargs["messages"]
    )


# ============================================================
# 2. PROVIDER AUGMENTATION TESTS
# ============================================================

class TestChatProviderAugmentation(unittest.TestCase):

    def test_advisory_request_unchanged(self):
        """No augmentation preserves the original system instruction."""
        provider, stream = make_provider()
        history = make_history()
        original_history = deepcopy(history)
        metadata = ResponseMetadata()

        with patch.multiple(
            chat_provider,
            SYSTEM_PROMPT="Base system instruction.",
            MAX_CONTEXT_EXCHANGES=3,
            MAX_CONTEXT_BYTES=6000,
        ):
            response = "".join(
                provider.stream_response(history, metadata)
            )

        messages = request_messages(provider)

        self.assertEqual(
            messages[0],
            {
                "role": "system",
                "content": "Base system instruction.",
            },
        )

        self.assertEqual(messages[1:], original_history)
        self.assertEqual(history, original_history)

        self.assertFalse(metadata.augmentation_requested)
        self.assertFalse(metadata.augmentation_acknowledged)
        self.assertEqual(metadata.augmentation_instruction_bytes, 0)

        self.assertEqual(response, "Mock assistant response.")
        self.assertEqual(metadata.finish_reason, "stop")

        provider.client.chat.completions.create.assert_called_once()
        stream.close.assert_called_once()

    def test_augmentation_is_request_scoped(self):
        """Augmentation changes only the request-specific system message."""
        provider, _ = make_provider()

        history = make_history()
        original_history = deepcopy(history)

        instruction = assemble_grouped_instruction([
            ["CLA"],
            ["CTX", "REQ"],
        ])

        metadata = ResponseMetadata()

        with patch.multiple(
            chat_provider,
            SYSTEM_PROMPT="Base system instruction.",
            MAX_CONTEXT_EXCHANGES=3,
            MAX_CONTEXT_BYTES=6000,
        ):
            list(
                provider.stream_response(
                    history,
                    metadata,
                    augmentation_instruction=instruction,
                )
            )

            messages = request_messages(provider)

            self.assertEqual(
                messages[0]["content"],
                f"Base system instruction.\n\n{instruction}",
            )

            self.assertEqual(messages[1:], original_history)
            self.assertEqual(history, original_history)

            self.assertTrue(metadata.augmentation_requested)
            self.assertTrue(metadata.augmentation_acknowledged)

            self.assertEqual(
                metadata.augmentation_instruction_bytes,
                len(instruction.encode("utf-8")),
            )

            # A subsequent ordinary request must not inherit
            # the previous request's augmentation instruction.
            next_metadata = ResponseMetadata()

            list(
                provider.stream_response(
                    history,
                    next_metadata,
                )
            )

            next_messages = request_messages(provider)

            self.assertEqual(
                next_messages[0]["content"],
                "Base system instruction.",
            )

            self.assertFalse(next_metadata.augmentation_requested)

        self.assertEqual(
            provider.client.chat.completions.create.call_count,
            2,
        )

    def test_augmentation_counts_toward_context_budget(self):
        """Augmentation bytes participate in context reduction."""
        provider, _ = make_provider()

        history = make_history()
        original_history = deepcopy(history)
        metadata = ResponseMetadata()

        instruction = assemble_grouped_instruction([
            ["GOAL", "CTX", "REQ"],
        ])

        system_instruction = (
            f"Base system instruction.\n\n{instruction}"
        )

        # Permit the augmented system instruction and the latest
        # user prompt, but not the preceding complete exchange.
        byte_budget = (
            len(system_instruction.encode("utf-8"))
            + len(history[-1]["content"].encode("utf-8"))
        )

        with patch.multiple(
            chat_provider,
            SYSTEM_PROMPT="Base system instruction.",
            MAX_CONTEXT_EXCHANGES=3,
            MAX_CONTEXT_BYTES=byte_budget,
        ):
            list(
                provider.stream_response(
                    history,
                    metadata,
                    augmentation_instruction=instruction,
                )
            )

        messages = request_messages(provider)

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[-1], original_history[-1])
        self.assertEqual(history, original_history)

        self.assertEqual(metadata.total_history_messages, 3)
        self.assertEqual(metadata.transmitted_history_messages, 1)
        self.assertEqual(metadata.omitted_history_messages, 2)
        self.assertTrue(metadata.context_reduced)

        self.assertEqual(
            metadata.transmitted_content_bytes,
            byte_budget,
        )

    def test_oversized_current_prompt_preserved(self):
        """The current user prompt is not truncated by augmentation."""
        provider, _ = make_provider()

        history = [
            {
                "role": "user",
                "content": "A" * 2000,
            }
        ]

        metadata = ResponseMetadata()

        with patch.multiple(
            chat_provider,
            SYSTEM_PROMPT="Base system instruction.",
            MAX_CONTEXT_EXCHANGES=3,
            MAX_CONTEXT_BYTES=100,
        ):
            list(
                provider.stream_response(
                    history,
                    metadata,
                    augmentation_instruction="Optional guidance.",
                )
            )

        messages = request_messages(provider)

        self.assertEqual(messages[-1], history[-1])

        self.assertGreater(
            metadata.transmitted_content_bytes,
            100,
        )

        self.assertFalse(metadata.context_reduced)

    def test_failed_augmented_request(self):
        """A failed request must not fabricate acknowledgement."""
        provider, _ = make_provider()

        provider.client.chat.completions.create.side_effect = (
            RuntimeError("Simulated provider failure.")
        )

        metadata = ResponseMetadata()

        with self.assertRaises(RuntimeError):
            list(
                provider.stream_response(
                    make_history(),
                    metadata,
                    augmentation_instruction="Optional guidance.",
                )
            )

        self.assertTrue(metadata.augmentation_requested)
        self.assertFalse(metadata.augmentation_acknowledged)
        self.assertIsNotNone(metadata.latency_seconds)

        provider.client.chat.completions.create.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)