"""
Regression tests for the explicit steering response contract.

Validate streaming behavior, suppression handling, malformed
responses and incomplete generation without hosted inference.
"""

import unittest
from types import SimpleNamespace

from companion.src.augmentation_response import (
    STEERING_RESPONSE_CONTRACT_VERSION,
    SUPPRESSION_REASONS,
    stream_steering_response,
)


class TestAugmentationResponse(unittest.TestCase):

    def process(self, text, chunk_size=8, finish_reason="stop"):
        metadata = SimpleNamespace(
            finish_reason=finish_reason,
        )

        chunks = [
            text[index:index + chunk_size]
            for index in range(0, len(text), chunk_size)
        ]

        raw_chunks = []

        visible = "".join(
            stream_steering_response(
                iter(chunks),
                metadata,
                raw_chunks,
            )
        )

        self.assertEqual("".join(raw_chunks), text)

        self.assertEqual(
            metadata.augmentation_contract_version,
            STEERING_RESPONSE_CONTRACT_VERSION,
        )

        return visible, metadata

    def test_valid_invitation(self):
        text = (
            "Steering suggestion: Specify your budget.\n\n"
            "Here is the proposed plan."
        )

        for chunk_size in (1, 3, 8, 1000):
            with self.subTest(chunk_size=chunk_size):
                visible, metadata = self.process(
                    text,
                    chunk_size,
                )

                self.assertEqual(visible, text)

                self.assertEqual(
                    metadata.augmentation_contract_status,
                    "invited",
                )

                self.assertIsNone(
                    metadata.augmentation_suppression_reason
                )

    def test_valid_suppression(self):
        for reason in SUPPRESSION_REASONS:
            with self.subTest(reason=reason):
                text = (
                    f"Steering suppressed: {reason}\n\n"
                    "Here is the answer."
                )

                visible, metadata = self.process(text)

                self.assertEqual(
                    visible.strip(),
                    "Here is the answer.",
                )

                self.assertEqual(
                    metadata.augmentation_contract_status,
                    "suppressed",
                )

                self.assertEqual(
                    metadata.augmentation_suppression_reason,
                    reason,
                )

    def test_missing_declaration(self):
        text = "Here is the ordinary assistant response."

        visible, metadata = self.process(text)

        self.assertEqual(visible, text)

        self.assertEqual(
            metadata.augmentation_contract_status,
            "invalid",
        )

    def test_unknown_suppression_reason(self):
        text = (
            "Steering suppressed: unknown_reason\n\n"
            "Here is the answer."
        )

        visible, metadata = self.process(text)

        self.assertEqual(visible, text)

        self.assertEqual(
            metadata.augmentation_contract_status,
            "invalid",
        )

        self.assertIsNone(
            metadata.augmentation_suppression_reason
        )

    def test_empty_invitation(self):
        text = (
            "Steering suggestion:\n\n"
            "Here is the answer."
        )

        visible, metadata = self.process(text)

        self.assertEqual(visible, text)

        self.assertEqual(
            metadata.augmentation_contract_status,
            "invalid",
        )

    def test_missing_answer(self):
        text = (
            "Steering suppressed: user_declined\n"
        )

        visible, metadata = self.process(text)

        self.assertEqual(visible, "")

        self.assertEqual(
            metadata.augmentation_contract_status,
            "invalid",
        )

    def test_truncated_generation(self):
        text = (
            "Steering suggestion: Specify your budget.\n\n"
            "Partial answer."
        )

        visible, metadata = self.process(
            text,
            finish_reason="length",
        )

        self.assertEqual(visible, text)

        self.assertEqual(
            metadata.augmentation_contract_status,
            "incomplete",
        )

    def test_interrupted_generation(self):
        metadata = SimpleNamespace(
            finish_reason=None,
        )

        raw_chunks = []

        def interrupted_stream():
            yield "Steering suggestion: Specify your budget.\n"
            raise RuntimeError("Simulated provider failure.")

        with self.assertRaises(RuntimeError):
            list(
                stream_steering_response(
                    interrupted_stream(),
                    metadata,
                    raw_chunks,
                )
            )

        self.assertEqual(
            metadata.augmentation_contract_status,
            "incomplete",
        )

        self.assertTrue(raw_chunks)


if __name__ == "__main__":
    unittest.main()