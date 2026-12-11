"""
Regression tests for public demonstration usage controls.

No hosted inference requests are made.
"""

import unittest

from companion.src.public_access import (
    reserve_prompt_attempt,
)
from unittest.mock import patch
from companion.src import public_access

class TestPublicAccess(unittest.TestCase):

    def test_valid_prompt(self):

        attempts = []

        self.assertIsNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=100
            )
        )

        self.assertEqual(attempts, [100])

    def test_prompt_limits(self):

        for prompt in (
            " ",
            "a" * 4001,
            "é" * 2001,
        ):

            attempts = []

            self.assertIsNotNone(
                reserve_prompt_attempt(
                    attempts, prompt, 0, now=100
                )
            )

            self.assertEqual(attempts, [])

    def test_conversation_limit(self):

        self.assertIsNotNone(
            reserve_prompt_attempt(
                [], "Hello", 30, now=100
            )
        )

        self.assertIsNone(
            reserve_prompt_attempt(
                [], "Hello", 29, now=100
            )
        )

    def test_cooldown(self):

        attempts = [100]

        self.assertIsNotNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=102
            )
        )

        self.assertIsNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=103
            )
        )

    def test_hourly_allowance(self):

        attempts = list(range(0, 120, 3))

        self.assertIsNotNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=200
            )
        )

        # The oldest request expires after one hour.
        self.assertIsNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=3600
            )
        )

        self.assertEqual(len(attempts), 40)

    def test_retry_counts_but_does_not_add_turn(self):

        attempts = []

        self.assertIsNone(
            reserve_prompt_attempt(
                attempts,
                "Hello",
                30,
                retry=True,
                now=100,
            )
        )

        self.assertEqual(attempts, [100])

        self.assertIsNotNone(
            reserve_prompt_attempt(
                attempts,
                "Hello",
                30,
                retry=True,
                now=101,
            )
        )

    def test_reset_does_not_restore_allowance(self):

        attempts = list(range(0, 120, 3))

        # A fresh conversation still uses the session allowance.
        self.assertIsNotNone(
            reserve_prompt_attempt(
                attempts, "Hello", 0, now=200
            )
        )

    def test_public_logging_excludes_exception_text(self):
        with patch.object(public_access, "PUBLIC_MODE", True):
            with self.assertLogs("companion", level="WARNING") as captured:
                try:
                    raise RuntimeError("sensitive request content")
                except RuntimeError:
                    public_access.log_current_exception()

        output = "\n".join(captured.output)
        self.assertIn("RuntimeError", output)
        self.assertNotIn("sensitive request content", output)

    def test_research_logging_preserves_traceback(self):
        with patch.object(public_access, "PUBLIC_MODE", False):
            with patch.object(public_access.traceback, "print_exc") as report:
                try:
                    raise RuntimeError("research diagnostic")
                except RuntimeError:
                    public_access.log_current_exception()

                report.assert_called_once()


if __name__ == "__main__":
    unittest.main()