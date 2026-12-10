"""
Regression tests for live steering profiles and trajectories.

Validate the cumulative measurement rules established in 3.1.4
using controlled, reproducible classification observations.

No model inference or external API requests are required.
"""

import unittest

from companion.src.steering_profile import (
    profile_for_turn,
    trajectory_for_turn,
)


GOAL = "goal_specification"
CTX = "context_provision"
REQ = "requirements_constraints"
REV = "correction_revision"


# ============================================================
# 1. CONTROLLED CLASSIFICATION FIXTURES
# ============================================================

def make_turn(
    task_id,
    position,
    tactics,
    uncertain=False,
):
    """
    Construct a captured analytical turn.

    tactics=None represents unavailable inference.
    tactics=[] represents valid No Steering.
    """

    if tactics is None:

        prediction = {
            "inference_status": "failed",
        }

    else:

        prediction = {
            "inference_status": "ok",
            "tactics": tactics,
            "no_steering": len(tactics) == 0,
            "uncertain_no_steering": uncertain,
        }

    return {
        "turn_id": f"{task_id}{position}",
        "task_id": task_id,
        "task_position": position,
        "steering_analysis": {
            "prediction": prediction,
        },
    }


# ============================================================
# 2. CUMULATIVE MEASUREMENT TESTS
# ============================================================

class SteeringProfileTests(unittest.TestCase):

    def test_density_denominator(self):
        """
        Exclude unavailable observations but retain No Steering.
        """

        state = {
            "turns": [
                make_turn("A", 1, [GOAL, CTX]),
                make_turn("A", 2, [REQ]),
                make_turn("A", 3, None),
                make_turn("A", 4, []),
                make_turn("A", 5, [REQ, REV]),
            ]
        }

        profile = profile_for_turn(state, "A5")

        self.assertEqual(
            profile["n_observed_turns"], 5
        )

        self.assertEqual(
            profile["n_available_turns"], 4
        )

        self.assertEqual(
            profile["n_unavailable_turns"], 1
        )

        self.assertAlmostEqual(
            profile["coverage"], 0.8
        )

        expected = {
            GOAL: 0.25,
            CTX: 0.25,
            REQ: 0.50,
            REV: 0.25,
        }

        for label, density in expected.items():

            self.assertAlmostEqual(
                profile["tactics"][label]["density"],
                density,
            )


    def test_all_predictions_unavailable(self):
        """Missing predictions must not create zero density."""

        state = {
            "turns": [
                make_turn("A", 1, None),
                make_turn("A", 2, None),
            ]
        }

        profile = profile_for_turn(state, "A2")

        self.assertEqual(
            profile["n_available_turns"], 0
        )

        for measurement in profile["tactics"].values():

            self.assertIsNone(
                measurement["density"]
            )

            self.assertIsNone(
                measurement["cumulative_presence"]
            )


    def test_uncertain_no_steering(self):
        """Advisory uncertainty does not erase an observation."""

        state = {
            "turns": [
                make_turn("A", 1, [REQ]),
                make_turn("A", 2, [], uncertain=True),
            ]
        }

        profile = profile_for_turn(state, "A2")

        self.assertEqual(
            profile["n_available_turns"], 2
        )

        self.assertEqual(
            profile["n_uncertain_no_steering"], 1
        )

        self.assertAlmostEqual(
            profile["tactics"][REQ]["density"], 0.5
        )


    def test_repetition_and_runs(self):
        """Unavailable predictions interrupt consecutive runs."""

        state = {
            "turns": [
                make_turn("A", 1, [REQ]),
                make_turn("A", 2, [REQ]),
                make_turn("A", 3, None),
                make_turn("A", 4, [REQ]),
            ]
        }

        profile = profile_for_turn(state, "A4")

        req = profile["tactics"][REQ]

        self.assertEqual(req["count"], 3)

        self.assertTrue(req["repeated"])

        self.assertEqual(req["current_run"], 1)

        self.assertEqual(req["max_run"], 2)


    def test_task_boundaries_and_future_exclusion(self):
        """Exclude previous tasks and future observations."""

        state = {
            "turns": [
                make_turn("A", 1, [REV]),
                make_turn("B", 1, [GOAL]),
                make_turn("B", 2, [REQ]),
                make_turn("B", 3, [REV]),
            ]
        }

        trajectory = trajectory_for_turn(state, "B2")

        self.assertEqual(len(trajectory), 2)

        first, second = trajectory

        self.assertAlmostEqual(
            first["tactics"][GOAL]["density"],
            1.0,
        )

        self.assertAlmostEqual(
            second["tactics"][GOAL]["density"],
            0.5,
        )

        self.assertAlmostEqual(
            second["tactics"][REV]["density"],
            0.0,
        )

        self.assertEqual(
            second["n_available_turns"],
            2,
        )


    def test_valid_zero_density(self):
        """Valid No Steering differs from unavailable inference."""

        state = {
            "turns": [
                make_turn("A", 1, []),
            ]
        }

        profile = profile_for_turn(state, "A1")

        self.assertEqual(
            profile["n_available_turns"], 1
        )

        for measurement in profile["tactics"].values():

            self.assertEqual(
                measurement["density"],
                0.0,
            )

            self.assertFalse(
                measurement["current_presence"]
            )


if __name__ == "__main__":
    unittest.main()