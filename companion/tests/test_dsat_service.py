"""
Regression tests for live FBK-03 inference.

Verify the published detector and the application's prediction-time
context adapter without making hosted LLM requests.

The direct-model comparisons establish runtime implementation
equivalence, not independent historical prediction parity.
"""

import unittest

import pandas as pd

from companion.src.dsat_service import (
    DSATService,
    classify_dsat,
    dsat_inputs_for_turn,
)

from companion.src.conversation_state import (
    create_conversation,
    submit_prompt,
    complete_turn,
    start_new_task,
    new_id,
)


# ============================================================
# 1. REUSABLE TEST CONVERSATION
# ============================================================

def example_conversation():
    """
    Create a controlled two-turn task.

    The second user prompt explicitly reacts to the first answer.
    Its assistant response has not yet been generated.
    """

    state = create_conversation(new_id())

    first = submit_prompt(
        state,
        "Write a Python sorting function.",
    )

    complete_turn(
        first,
        "Here is a function that sorts a list.",
        {},
    )

    second = submit_prompt(
        state,
        "That's wrong. It doesn't handle duplicates.",
    )

    return state, first, second


# ============================================================
# 2. DETERMINISTIC INPUT AND DECISION TESTS
# ============================================================

class DSATContextTests(unittest.TestCase):

    def test_first_turn_context(self):
        """Opening prompts use an empty previous response."""

        state, first, _ = example_conversation()

        context = dsat_inputs_for_turn(
            state,
            first["turn_id"],
        )

        self.assertEqual(
            context["previous_response"],
            "",
        )

        self.assertIsNone(
            context["previous_turn_id"]
        )


    def test_preceding_response(self):
        """The current prompt evaluates the preceding response."""

        state, first, second = example_conversation()

        context = dsat_inputs_for_turn(
            state,
            second["turn_id"],
        )

        self.assertEqual(
            context["user_prompt"],
            second["user_prompt"],
        )

        self.assertEqual(
            context["previous_response"],
            first["assistant_response"],
        )

        self.assertEqual(
            context["previous_turn_id"],
            first["turn_id"],
        )


    def test_task_boundary(self):
        """Prior tasks must not supply DSAT response context."""

        state, _, second = example_conversation()

        complete_turn(
            second,
            "Here is a corrected function.",
            {},
        )

        start_new_task(state)

        new_turn = submit_prompt(
            state,
            "Explain linear regression.",
        )

        context = dsat_inputs_for_turn(
            state,
            new_turn["turn_id"],
        )

        self.assertEqual(context["task_position"], 1)

        self.assertEqual(
            context["previous_response"],
            "",
        )


    def test_future_response_exclusion(self):
        """Completing the target response cannot change its inputs."""

        state, _, second = example_conversation()

        before = dsat_inputs_for_turn(
            state,
            second["turn_id"],
        )

        complete_turn(
            second,
            "This response was not available at prediction time.",
            {},
        )

        after = dsat_inputs_for_turn(
            state,
            second["turn_id"],
        )

        self.assertEqual(before, after)


    def test_decision_and_uncertainty(self):
        """Preserve inclusive detection and strict uncertainty."""

        threshold = 0.2
        band = 0.1

        result = classify_dsat(
            0.199,
            threshold,
            band,
        )

        self.assertFalse(result["dsat_pred"])
        self.assertTrue(result["dsat_uncertain"])

        result = classify_dsat(
            0.2,
            threshold,
            band,
        )

        self.assertTrue(result["dsat_pred"])
        self.assertTrue(result["dsat_uncertain"])

        result = classify_dsat(
            0.6,
            threshold,
            band,
        )

        self.assertTrue(result["dsat_pred"])
        self.assertFalse(result["dsat_uncertain"])

        # At the lower uncertainty boundary, equality is excluded.
        result = classify_dsat(
            0.1,
            threshold,
            band,
        )

        self.assertFalse(result["dsat_uncertain"])

        with self.assertRaises(ValueError):

            classify_dsat(
                float("nan"),
                threshold,
                band,
            )


# ============================================================
# 3. FROZEN DETECTOR AND RUNTIME ADAPTER
# ============================================================

class DSATModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Load the verified detector once for the test class."""

        cls.service = DSATService()


    def test_frozen_detector_contract(self):
        """Confirm approved model identity and operating point."""

        self.assertEqual(
            self.service.config["detector_version"],
            "feedback-detectors-1.0.0",
        )

        self.assertEqual(
            self.service.threshold,
            0.2,
        )

        self.assertEqual(
            self.service.uncertainty_half_width,
            0.1,
        )

        self.assertEqual(
            list(self.service.model.classes_),
            [0, 1],
        )


    def test_direct_model_parity(self):
        """
        Compare runtime scores with the original fitted pipeline.

        Test both opening and follow-up turns, including an
        unclassified target assistant response.
        """

        state, first, second = example_conversation()

        # Construct reference inputs independently of the
        # application adapter being tested.
        reference_inputs = pd.DataFrame([
            {
                "user_prompt": first["user_prompt"],
                "previous_response": "",
            },
            {
                "user_prompt": second["user_prompt"],
                "previous_response":
                    first["assistant_response"],
            },
        ])

        reference_scores = (
            self.service.model.predict_proba(
                reference_inputs
            )[:, 1]
        )

        for index, turn in enumerate([first, second]):

            actual = self.service.analyze_turn(
                state,
                turn["turn_id"],
            )

            expected = float(reference_scores[index])

            with self.subTest(turn=index + 1):

                self.assertEqual(
                    actual["inference_status"],
                    "ok",
                )

                self.assertEqual(
                    actual["dsat_status"],
                    "restricted",
                )

                self.assertAlmostEqual(
                    actual["dsat_score"],
                    expected,
                    delta=1e-9,
                )

                self.assertEqual(
                    actual["dsat_pred"],
                    expected >= 0.2,
                )

                self.assertEqual(
                    actual["dsat_uncertain"],
                    abs(expected - 0.2) < 0.1,
                )


if __name__ == "__main__":
    unittest.main()