"""
Regression tests for frozen trailing Aggravation.

Tests verify the two-turn probability window, missingness,
uncertainty handling, task boundaries, and parity with the
original Pandas-based research calculation from 3.1.2.
"""

import unittest

import pandas as pd

from companion.src.aggravation import (
    verify_specification,
    trailing_aggravation,
    aggravation_for_turn,
)


# ============================================================
# 1. CONTROLLED DSAT OBSERVATIONS
# ============================================================

def observation(score):
    """Construct an available restricted DSAT observation."""

    return {
        "inference_status": "ok",
        "dsat_status": "restricted",
        "dsat_score": score,
        "dsat_pred": score >= 0.2,
        "dsat_uncertain": abs(score - 0.2) < 0.1,
    }


def unavailable():
    """Represent an attempted but unavailable prediction."""

    return {
        "inference_status": "failed",
        "dsat_status": "unavailable",
        "dsat_score": None,
        "dsat_pred": None,
        "dsat_uncertain": None,
    }


# ============================================================
# 2. FROZEN MEASUREMENT CONTRACT
# ============================================================

class AggravationTests(unittest.TestCase):

    def test_published_specification(self):
        """Verify the original measurement artifact."""

        spec = verify_specification()

        self.assertEqual(spec["window"], 2)
        self.assertEqual(spec["definition"], "probability")
        self.assertEqual(spec["min_observed_turns"], 1)


    def test_opening_turn(self):
        """One observed turn provides a valid incomplete window."""

        result = trailing_aggravation([
            observation(0.12)
        ])

        self.assertAlmostEqual(
            result["aggravation"],
            0.12,
        )

        self.assertTrue(
            result["aggravation_valid"]
        )

        self.assertFalse(
            result["aggravation_window_complete"]
        )


    def test_two_turn_mean(self):
        """Only the final two task positions contribute."""

        result = trailing_aggravation([
            observation(0.90),
            observation(0.10),
            observation(0.30),
        ])

        self.assertAlmostEqual(
            result["aggravation"],
            0.20,
        )

        self.assertEqual(
            result["window_positions"],
            [2, 3],
        )

        self.assertTrue(
            result["aggravation_window_complete"]
        )


    def test_missing_observations(self):
        """Missing signals are excluded after window selection."""

        result = trailing_aggravation([
            observation(0.90),
            unavailable(),
            observation(0.20),
        ])

        # The earlier 0.90 observation is outside the window.
        # The unavailable observation must not become zero.
        self.assertAlmostEqual(
            result["aggravation"],
            0.20,
        )

        self.assertEqual(
            result["aggravation_n_observed"],
            1,
        )

        self.assertTrue(
            result["aggravation_window_complete"]
        )

        # Both final positions unavailable: do not search backward
        # for an older usable score.
        result = trailing_aggravation([
            observation(0.90),
            unavailable(),
            unavailable(),
        ])

        self.assertIsNone(
            result["aggravation"]
        )

        self.assertFalse(
            result["aggravation_valid"]
        )


    def test_negative_and_uncertain_observations(self):
        """
        Negative and uncertain predictions remain observed.

        Aggravation averages continuous probabilities rather
        than averaging only positive binary classifications.
        """

        low = observation(0.05)
        uncertain = observation(0.15)

        self.assertFalse(low["dsat_pred"])
        self.assertFalse(uncertain["dsat_pred"])
        self.assertTrue(uncertain["dsat_uncertain"])

        result = trailing_aggravation([
            low,
            uncertain,
        ])

        self.assertAlmostEqual(
            result["aggravation"],
            0.10,
        )

        self.assertEqual(
            result["aggravation_n_observed"],
            2,
        )


    def test_zero_score_is_observed(self):
        """An observed zero differs from an unavailable score."""

        result = trailing_aggravation([
            observation(0.0),
            observation(0.4),
        ])

        self.assertAlmostEqual(
            result["aggravation"],
            0.2,
        )

        self.assertEqual(
            result["denominator"],
            2,
        )


    def test_task_boundaries_and_future_exclusion(self):
        """Only the target task prefix may influence its measure."""

        state = {
            "turns": [
                {
                    "turn_id": "A1",
                    "task_id": "A",
                    "task_position": 1,
                    "dsat_analysis": observation(0.95),
                },
                {
                    "turn_id": "B1",
                    "task_id": "B",
                    "task_position": 1,
                    "dsat_analysis": observation(0.10),
                },
                {
                    "turn_id": "B2",
                    "task_id": "B",
                    "task_position": 2,
                    "dsat_analysis": observation(0.30),
                },
                {
                    "turn_id": "B3",
                    "task_id": "B",
                    "task_position": 3,
                    "dsat_analysis": observation(0.99),
                },
            ]
        }

        opening = aggravation_for_turn(
            state,
            "B1",
        )

        self.assertAlmostEqual(
            opening["aggravation"],
            0.10,
        )

        current = aggravation_for_turn(
            state,
            "B2",
        )

        self.assertAlmostEqual(
            current["aggravation"],
            0.20,
        )

        self.assertEqual(
            current["window_turn_ids"],
            ["B1", "B2"],
        )

        # Changing a later observation cannot alter an earlier
        # prediction-time measurement.
        state["turns"][-1]["dsat_analysis"] = observation(0.01)

        after = aggravation_for_turn(
            state,
            "B2",
        )

        self.assertEqual(current, after)


    # ========================================================
    # 3. PARITY WITH THE ORIGINAL RESEARCH FORMULA
    # ========================================================

    def test_original_formula_parity(self):
        """
        Compare against the original grouped Pandas calculation.

        Include multiple task lengths, valid negatives, missing
        observations, and complete/incomplete rolling windows.
        """

        episodes = [
            [0.05, 0.80, 0.10, None, None, 0.40],
            [None, 0.20, 0.15, 0.60],
            [0.00],
            [None],
            [0.90, None, 0.00, 0.30],
        ]

        rows = []

        for episode_id, scores in enumerate(episodes):

            for position, score in enumerate(
                scores,
                start=1,
            ):

                rows.append({
                    "episode_id": episode_id,
                    "position": position,
                    "dsat_score": score,
                    "dsat_obs": (
                        None
                        if score is None
                        else int(score >= 0.2)
                    ),
                })

        frame = pd.DataFrame(rows)

        # Reproduce the probability branch of the original
        # FLW-02.01 trailing_measure() implementation.
        x = frame["dsat_obs"]

        def rolling_sum(series):

            return series.groupby(
                frame["episode_id"],
                sort=False,
            ).transform(
                lambda s: s.rolling(
                    2,
                    min_periods=1,
                ).sum()
            )

        n_observed = rolling_sum(
            x.notna().astype(float)
        )

        numerator = rolling_sum(
            frame["dsat_score"]
            .where(x.notna())
            .fillna(0.0)
        )

        expected = (
            numerator / n_observed.where(n_observed > 0)
        ).where(n_observed >= 1)

        # Calculate the live implementation incrementally,
        # one task turn at a time.
        index = 0

        for scores in episodes:

            history = []

            for position, score in enumerate(
                scores,
                start=1,
            ):

                history.append(
                    unavailable()
                    if score is None
                    else observation(score)
                )

                actual = trailing_aggravation(
                    history
                )

                with self.subTest(row=index):

                    reference = expected.iloc[index]

                    if pd.isna(reference):

                        self.assertIsNone(
                            actual["aggravation"]
                        )

                    else:

                        self.assertAlmostEqual(
                            actual["aggravation"],
                            reference,
                            delta=1e-12,
                        )

                    self.assertEqual(
                        actual["aggravation_n_observed"],
                        int(n_observed.iloc[index]),
                    )

                    self.assertEqual(
                        actual["aggravation_window_complete"],
                        position >= 2,
                    )

                    self.assertEqual(
                        actual["aggravation_valid"],
                        n_observed.iloc[index] >= 1,
                    )

                index += 1

        print(
            f"\nAggravation formula parity: "
            f"{index} synthetic turn positions."
        )


if __name__ == "__main__":
    unittest.main()