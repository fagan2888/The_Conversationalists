"""
Regression tests for prediction-time behavioral features.

Historical fixtures remain local. Tests identify feature names and
fixture positions rather than printing original conversation text.

The historical parity test independently reconstructs numerical
features from raw message histories and compares them against the
published Phase II feature values.
"""

import json
import math
from pathlib import Path
import unittest

from companion.src.behavioral_features import (
    extract_behavioral_features,
    features_for_turn,
)


# ============================================================
# Locate the local research artifacts
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "data/local_artifacts/2.4.1/final"


# ============================================================
# Behavioral feature regression tests
# ============================================================

class BehavioralFeatureTests(unittest.TestCase):
    """
    Check research definitions, time availability, and task isolation.
    """

    def test_literal_text_structure(self):
        """Verify the exact mechanical text measurements."""

        # Full-width digits are not ASCII digits.
        # Punctuation and whitespace remain part of the measured prompt.
        # A single code fence is sufficient for the presence indicator.
        prompt = "- A 12?\n2. b\n```x\n９"

        f = extract_behavioral_features(prompt, [])

        self.assertEqual(f["prompt_char_count"], len(prompt))
        self.assertEqual(f["prompt_word_count"], 7)
        self.assertEqual(f["prompt_digit_count"], 3)
        self.assertEqual(f["prompt_question_mark_count"], 1)
        self.assertEqual(f["prompt_list_marker_count"], 2)
        self.assertEqual(f["prompt_has_code_fence"], 1)


    def test_first_turn_missingness(self):
        """Ensure nonexistent history is represented as missing."""

        # Six current measurements, two cumulative counts, and position
        # are defined. The other 20 features require preceding history.
        f = extract_behavioral_features("Hello", [])

        self.assertEqual(len(f), 29)

        self.assertEqual(
            sum(math.isnan(v) for v in f.values()),
            20,
        )

        self.assertEqual(f["cumulative_prompt_chars"], 5)
        self.assertEqual(f["n_prior_exchanges"], 0)


    def test_signed_changes_ratios_and_jaccard(self):
        """Validate changes, cumulative counts, and text relationships."""

        prior = [
            {
                "user_prompt": "A cat",
                "assistant_response": "A cat sleeps?",
            }
        ]

        f = extract_behavioral_features("cat", prior)

        # Prompt becomes shorter rather than longer.
        self.assertEqual(f["prompt_char_change"], -2)
        self.assertEqual(f["prompt_word_change"], -1)

        self.assertAlmostEqual(
            f["prompt_char_relative_change"],
            -0.4,
        )

        # Current and previous user prompts.
        self.assertAlmostEqual(
            f["prompt_previous_jaccard"],
            0.5,
        )

        # Previous user prompt and previous assistant response.
        self.assertAlmostEqual(
            f["previous_exchange_jaccard"],
            2 / 3,
        )

        # Current user prompt and previous assistant response.
        self.assertAlmostEqual(
            f["current_prompt_previous_response_jaccard"],
            1 / 3,
        )

        # Direction of cross-message length ratios.
        self.assertAlmostEqual(
            f["previous_response_to_prompt_char_ratio"],
            13 / 5,
        )

        self.assertAlmostEqual(
            f["current_prompt_to_previous_response_char_ratio"],
            3 / 13,
        )

        # Running totals include the current prompt.
        self.assertEqual(f["cumulative_prompt_chars"], 8)
        self.assertEqual(f["cumulative_prompt_words"], 3)

        # The second turn still has insufficient timing history.
        self.assertTrue(
            math.isnan(f["historical_assistant_gap_minutes"])
        )


    def test_empty_historical_messages(self):
        """Distinguish empty historical content from absent exchanges."""

        # Historical null content differs from a nonexistent exchange.
        prior = [
            {
                "user_prompt": None,
                "assistant_response": None,
            }
        ]

        f = extract_behavioral_features("Go", prior)

        self.assertEqual(f["previous_response_char_count"], 0)
        self.assertEqual(f["previous_response_has_code_fence"], 0)

        # One empty and one nonempty word set produces zero overlap.
        self.assertEqual(f["prompt_previous_jaccard"], 0)

        # Two empty word sets produce an undefined similarity.
        self.assertTrue(
            math.isnan(f["previous_exchange_jaccard"])
        )

        # Zero denominators must remain undefined.
        self.assertTrue(
            math.isnan(f["prompt_char_relative_change"])
        )

        self.assertTrue(
            math.isnan(
                f["current_prompt_to_previous_response_word_ratio"]
            )
        )


    def test_historical_timing(self):
        """Verify historical intervals and missing timestamp behavior."""

        prior = [
            {
                "user_prompt": "One",
                "assistant_response": "A",
                "assistant_completed_at": "2026-12-01T12:00:00+00:00",
            },
            {
                "user_prompt": "Two",
                "assistant_response": "B",
                "assistant_completed_at": "2026-12-01T12:02:30+00:00",
            },
        ]

        f = extract_behavioral_features("Three", prior)

        # Two and a half minutes between the prior responses.
        self.assertEqual(
            f["historical_assistant_gap_minutes"],
            2.5,
        )

        # Missing timestamps stay missing rather than becoming zero.
        incomplete = [
            prior[0],
            {
                **prior[1],
                "assistant_completed_at": None,
            },
        ]

        self.assertTrue(
            math.isnan(
                extract_behavioral_features(
                    "Three",
                    incomplete,
                )["historical_assistant_gap_minutes"]
            )
        )

        # The original methodology rejects negative timing intervals.
        with self.assertRaises(ValueError):

            extract_behavioral_features(
                "Three",
                list(reversed(prior)),
            )


    def test_task_boundary_and_future_leakage(self):
        """Confirm task isolation and prediction-time availability."""

        # Replaying a target in task B must not include task A, its own
        # assistant response, or a future exchange in task B.
        turns = [
            {
                "turn_id": "1",
                "task_id": "A",
                "task_position": 1,
                "user_prompt": "Old task",
                "assistant_response": "Old answer",
                "status": "complete",
            },
            {
                "turn_id": "2",
                "task_id": "B",
                "task_position": 1,
                "user_prompt": "New",
                "assistant_response": "Target answer",
                "status": "complete",
            },
            {
                "turn_id": "3",
                "task_id": "B",
                "task_position": 2,
                "user_prompt": "Future prompt",
                "assistant_response": "Future answer",
                "status": "complete",
            },
        ]

        # Task B begins with no eligible preceding exchanges.
        f = features_for_turn({"turns": turns}, "2")

        self.assertEqual(f["n_prior_exchanges"], 0)
        self.assertEqual(f["cumulative_prompt_chars"], 3)

        self.assertTrue(
            math.isnan(f["previous_response_char_count"])
        )

        # The next turn may use the first completed exchange in task B.
        f = features_for_turn({"turns": turns}, "3")

        self.assertEqual(f["n_prior_exchanges"], 1)

        self.assertEqual(
            f["previous_response_char_count"],
            len("Target answer"),
        )

        # An unresolved preceding exchange is not valid model context.
        turns[1]["status"] = "failed"

        with self.assertRaises(ValueError):
            features_for_turn({"turns": turns}, "3")


    # ========================================================
    # Historical feature parity
    # ========================================================

    def test_historical_fixture_parity(self):
        """
        Reconstruct all 28 non-timing features on reviewed fixtures.

        The expected values come directly from the original Phase II
        validation artifacts, not from another implementation of
        the new live feature extractor.
        """

        bundle = ARTIFACTS / "bundle/steering-svm03-platt-1.1.0"

        config = json.loads(
            (bundle / "frozen_inference_configuration.json")
            .read_text(encoding="utf-8")
        )

        fixtures = json.loads(
            (ARTIFACTS / "validation/inference_fixtures.json")
            .read_text(encoding="utf-8")
        )

        # The historical fixtures contain independently calculated
        # feature references. Synthetic interface cases do not
        # necessarily contain historical numerical measurements.
        reviewed = [
            row for row in fixtures
            if row.get("expected_labels") is not None
        ]

        self.assertEqual(len(reviewed), 36)

        comparisons = 0

        for i, row in enumerate(reviewed):

            # Reconstruct full prior exchanges, not only the short text
            # window used internally by the frozen classifier.
            messages = row["history_messages"]

            self.assertEqual(
                len(messages),
                2 * row["n_prior_exchanges"],
            )

            prior = []

            for j in range(0, len(messages), 2):

                self.assertEqual(
                    messages[j]["role"],
                    "user",
                )

                self.assertEqual(
                    messages[j + 1]["role"],
                    "assistant",
                )

                prior.append({
                    "user_prompt": messages[j]["content"],
                    "assistant_response": messages[j + 1]["content"],
                })

            # Calculate live features independently from raw text.
            actual = extract_behavioral_features(
                row["user_prompt"],
                prior,
            )

            # Validate both feature names and the frozen feature order.
            self.assertEqual(
                list(actual),
                config["numerical_features"],
            )

            for name, value in actual.items():

                if name == "historical_assistant_gap_minutes":

                    # Raw timestamps are absent from the fixtures.
                    # Timing is covered by a separate controlled test.
                    continue

                with self.subTest(fixture=i, feature=name):

                    expected = row[name]

                    if expected is None:

                        self.assertTrue(math.isnan(value))

                    else:

                        # Small tolerance accommodates JSON export
                        # precision without concealing substantive
                        # feature calculation discrepancies.
                        self.assertAlmostEqual(
                            value,
                            expected,
                            delta=1e-9,
                        )

                    comparisons += 1

        # Confirm that every expected comparison was performed.
        self.assertEqual(comparisons, 1008)


if __name__ == "__main__":
    unittest.main()