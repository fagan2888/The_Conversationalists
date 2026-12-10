"""
Regression tests for the frozen 3.1.4 benchmark service.

Validate publication integrity, historical lookup correctness,
eligibility enforcement, exact-position matching, and live
profile comparison.

No hosted inference or historical estimation is required.
"""

import unittest

from companion.src.benchmark_service import (
    BenchmarkService,
    PRIMARY_REFERENCE,
    REFERENCE_POPULATIONS,
    REFERENCE_FIELDS,
)

from companion.src.steering_profile import (
    STEERING_LABELS,
    profile_for_turn,
)


GOAL = "goal_specification"
REQ = "requirements_constraints"
REV = "correction_revision"


class BenchmarkServiceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Load and verify the published library once."""

        cls.service = BenchmarkService()


    # ========================================================
    # 1. FROZEN PUBLICATION CONTRACT
    # ========================================================

    def test_publication_contract(self):
        """Confirm the identity of the current publication."""

        self.assertEqual(
            self.service.n_references, 984
        )

        self.assertEqual(
            self.service.n_eligible, 519
        )

        self.assertEqual(
            self.service.maximum_position, 41
        )

        self.assertEqual(
            PRIMARY_REFERENCE,
            "Lower Aggravation",
        )


    def test_known_reference(self):
        """
        Reproduce a historical record independently inspected
        in the published benchmark table.
        """

        result = self.service.lookup(
            position=3,
            label=REQ,
        )

        self.assertEqual(
            result["status"],
            "eligible",
        )

        self.assertEqual(
            result["parent_conversations"],
            19489,
        )

        self.assertAlmostEqual(
            result["mean_density"],
            0.444804,
            delta=1e-6,
        )

        self.assertAlmostEqual(
            result["density_p25"],
            0.0,
            delta=1e-9,
        )

        self.assertAlmostEqual(
            result["density_p75"],
            2 / 3,
            delta=1e-6,
        )


    def test_reference_population_selection(self):
        """Different populations retain their own estimates."""

        expected = {
            "Lower Aggravation": (
                19489, 0.124914
            ),
            "High Aggravation": (
                8048, 0.367714
            ),
            "All Episodes": (
                27111, 0.194389
            ),
        }

        for population, values in expected.items():

            result = self.service.lookup(
                position=3,
                label=REV,
                population=population,
            )

            self.assertEqual(
                result["reference_population"],
                population,
            )

            self.assertEqual(
                result["parent_conversations"],
                values[0],
            )

            self.assertAlmostEqual(
                result["mean_density"],
                values[1],
                delta=1e-6,
            )


    # ========================================================
    # 2. COMPLETE LIBRARY AVAILABILITY AUDIT
    # ========================================================

    def test_all_reference_eligibility(self):
        """
        Traverse all 984 published keys.

        Confirm the published eligibility counts and ensure
        ineligible reference statistics are withheld.
        """

        expected = {
            "All Episodes": 197,
            "High Aggravation": 149,
            "Lower Aggravation": 173,
        }

        total_checked = 0

        for population in REFERENCE_POPULATIONS:

            eligible_count = 0

            for position in range(1, 42):

                for label in STEERING_LABELS:

                    result = self.service.lookup(
                        position,
                        label,
                        population,
                    )

                    self.assertNotEqual(
                        result["status"],
                        "not_found",
                    )

                    if result["reference_eligible"]:

                        eligible_count += 1

                        self.assertEqual(
                            result["status"],
                            "eligible",
                        )

                        self.assertIsNotNone(
                            result["mean_density"]
                        )

                    else:

                        self.assertEqual(
                            result["status"],
                            "ineligible",
                        )

                        for field in REFERENCE_FIELDS:

                            self.assertIsNone(
                                result[field]
                            )

                    total_checked += 1

            self.assertEqual(
                eligible_count,
                expected[population],
            )

        self.assertEqual(total_checked, 984)

        print(
            f"\nHistorical benchmark keys checked: "
            f"{total_checked:,}"
        )


    # ========================================================
    # 3. UNSUPPORTED AND INVALID LOOKUPS
    # ========================================================

    def test_unsupported_position(self):
        """Never substitute a nearby historical position."""

        result = self.service.lookup(
            position=42,
            label=REQ,
        )

        self.assertEqual(
            result["position"], 42
        )

        self.assertEqual(
            result["status"], "not_found"
        )

        self.assertFalse(
            result["reference_eligible"]
        )

        self.assertIsNone(
            result["mean_density"]
        )


    def test_invalid_keys(self):
        """Reject invalid positions, labels and populations."""

        with self.assertRaises(ValueError):

            self.service.lookup(0, REQ)

        with self.assertRaises(TypeError):

            self.service.lookup(3.5, REQ)

        with self.assertRaises(ValueError):

            self.service.lookup(3, "unknown_tactic")

        with self.assertRaises(ValueError):

            self.service.lookup(
                3,
                REQ,
                "unknown_population",
            )


    # ========================================================
    # 4. LIVE PROFILE COMPATIBILITY
    # ========================================================

    def test_live_profile_comparison(self):
        """
        Construct a controlled three-turn steering profile
        and compare it against real historical references.
        """

        state = {"turns": []}

        classifications = [
            [GOAL, REQ],
            [],
            [REQ, REV],
        ]

        for position, labels in enumerate(
            classifications,
            start=1,
        ):

            state["turns"].append({

                "task_id": "A",

                "turn_id": f"A{position}",

                "task_position": position,

                "steering_analysis": {
                    "prediction": {
                        "inference_status": "ok",
                        "tactics": labels,
                        "no_steering": not labels,
                        "uncertain_no_steering": False,
                    }
                },
            })

        profile = profile_for_turn(
            state,
            "A3",
        )

        comparison = self.service.compare_profile(
            profile
        )

        self.assertEqual(
            len(comparison), 8
        )

        req = next(
            row for row in comparison
            if row["label"] == REQ
        )

        self.assertEqual(
            req["position"], 3
        )

        self.assertAlmostEqual(
            req["observed_density"],
            2 / 3,
        )

        self.assertAlmostEqual(
            req["density_difference"],
            2 / 3 - 0.444804,
            delta=1e-6,
        )

        self.assertTrue(
            req["reference_eligible"]
        )


if __name__ == "__main__":
    unittest.main()