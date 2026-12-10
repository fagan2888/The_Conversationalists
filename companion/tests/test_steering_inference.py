"""
Regression tests for the frozen SVM-03 steering inference bundle.

Research provenance
-------------------
2.1.1: Fitted preprocessing pipeline and classical classifiers.
2.3.3: Frozen Platt calibration and category-specific thresholds.
2.4.1: Packaged inference implementation and validation fixtures.

Validation objectives
---------------------
1. Verify the integrity of the published inference bundle.
2. Confirm successful deserialization in the local environment.
3. Reproduce published historical and synthetic fixture predictions.
4. Confirm parity between batch and individual-turn inference.
5. Preserve the distinction between unavailable predictions and
   valid No Steering classifications.

These tests do not retrain or modify any fitted research component.
No external LLM requests or network access are required.

Historical conversation content remains local and is not printed.
"""

import importlib.util
import json
import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd

from sklearn.exceptions import InconsistentVersionWarning


# ============================================================
# 1. LOCATE THE FROZEN RESEARCH ARTIFACTS
# ============================================================

# Resolve paths relative to the repository rather than depending
# on the current working directory.
ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "data/local_artifacts/2.4.1/final"

BUNDLE = (
    ARTIFACTS
    / "bundle"
    / "steering-svm03-platt-1.1.0"
)

VALIDATION = ARTIFACTS / "validation"

# JSON export precision and minor floating-point differences
# across operating systems may prevent bitwise equality.
#
# This tolerance is deliberately small. Binary predictions and
# uncertainty decisions must still match exactly.
NUMERICAL_TOLERANCE = 1e-9


# ============================================================
# 2. FROZEN MODULE LOADING
# ============================================================

def load_frozen_module():
    """
    Import the original packaged inference implementation.

    The module is loaded directly from the published research
    bundle rather than copied or rewritten.

    This preserves the original implementation and allows its
    bundled file checksums to remain valid.

    Only trusted research artifacts should be loaded because
    Python modules and Joblib files can execute code.
    """

    module_path = BUNDLE / "steering_inference.py"

    if not module_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen inference module: {module_path}"
        )

    # Give the frozen module a distinct import identity so it
    # cannot be confused with future application service modules.
    module_name = "_frozen_steering_inference"

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Could not construct frozen inference module."
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    # Execute the original module without altering its source.
    spec.loader.exec_module(module)

    return module


def read_json(path: Path):
    """Read a published JSON artifact without modifying it."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ============================================================
# 3. REGRESSION TEST SUITE
# ============================================================

class SteeringInferenceTests(unittest.TestCase):
    """
    Validate the sealed research classifier against its
    published prediction references.

    The fitted model is loaded once for the entire test class
    rather than repeatedly deserialized for each test.
    """

    @classmethod
    def setUpClass(cls):
        """
        Load the trusted bundle and historical validation data.

        A failure here indicates that the inference environment
        or published artifact bundle is not ready for use.
        """

        # ----------------------------------------------------
        # 3.1 Load the reference artifacts
        # ----------------------------------------------------

        cls.fixtures = read_json(
            VALIDATION / "inference_fixtures.json"
        )

        expected = read_json(
            VALIDATION / "fixture_predictions.json"
        )

        cls.config = read_json(
            BUNDLE / "frozen_inference_configuration.json"
        )

        # Index reference predictions by fixture identity rather
        # than assuming that both JSON files share the same order.
        cls.expected_by_id = {
            row["fixture_id"]: row
            for row in expected
        }

        if len(cls.expected_by_id) != len(expected):
            raise ValueError(
                "Duplicate fixture IDs in reference predictions."
            )

        # ----------------------------------------------------
        # 3.2 Import the published inference implementation
        # ----------------------------------------------------

        module = load_frozen_module()

        # Do not silently accept a scikit-learn serialization
        # version mismatch.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                InconsistentVersionWarning,
            )

            # verify=True activates the original bundle's
            # checksum and frozen-configuration verification.
            cls.engine = module.SteeringInference(
                bundle_dir=BUNDLE,
                verify=True,
            )

        # ----------------------------------------------------
        # 3.3 Generate the batch inference baseline
        # ----------------------------------------------------

        # Use the published fixture features here, not the new
        # live feature extractor. This isolates model inference
        # parity from feature engineering parity.
        cls.batch = cls.engine.predict_batch(
            cls.fixtures
        )

    # ========================================================
    # 4. SHARED COMPARISON UTILITIES
    # ========================================================

    def assert_field_equal(
        self,
        actual,
        expected,
        field: str,
    ):
        """
        Compare an individual scalar prediction field.

        Missing values must remain missing.

        Floating-point model scores and probabilities use a
        small numerical tolerance. Decisions, statuses, metadata,
        and categorical fields require exact equality.
        """

        # Pandas may represent missing values as pd.NA, NaN,
        # or None. Treat these as equivalent missing observations.
        expected_missing = bool(pd.isna(expected))
        actual_missing = bool(pd.isna(actual))

        self.assertEqual(
            actual_missing,
            expected_missing,
            msg=f"Missingness mismatch: {field}",
        )

        if expected_missing:
            return

        # Raw margins and calibrated probabilities may contain
        # small platform-dependent floating-point differences.
        if field.startswith(("score_", "prob_")):

            self.assertAlmostEqual(
                float(actual),
                float(expected),
                delta=NUMERICAL_TOLERANCE,
                msg=f"Numerical mismatch: {field}",
            )

        else:

            # Binary decisions, uncertainty flags, context
            # metadata, and configuration identifiers must match.
            self.assertEqual(
                actual,
                expected,
                msg=f"Exact-value mismatch: {field}",
            )

    # ========================================================
    # 5. BUNDLE INTEGRITY AND CONFIGURATION
    # ========================================================

    def test_frozen_bundle_contract(self):
        """
        Confirm the identity and dimensions of the loaded model.

        Successful initialization also establishes that the
        original bundle integrity checks completed successfully.
        """

        self.assertEqual(
            self.engine.versions["model_id"],
            "SVM-03",
        )

        self.assertEqual(
            self.engine.versions["bundle_version"],
            "steering-svm03-platt-1.1.0",
        )

        self.assertEqual(
            self.engine.labels,
            self.config["labels"],
        )

        self.assertEqual(
            self.engine.numeric_features,
            self.config["numerical_features"],
        )

        self.assertEqual(len(self.engine.labels), 8)
        self.assertEqual(len(self.engine.numeric_features), 29)

    # ========================================================
    # 6. HISTORICAL PREDICTION PARITY
    # ========================================================

    def test_published_fixture_prediction_parity(self):
        """
        Reproduce every published fixture prediction.

        Validate the complete published output contract,
        including raw margins, calibrated probabilities,
        binary decisions, uncertainty indicators, context
        diagnostics, and model provenance.
        """

        self.assertEqual(len(self.fixtures), 47)
        self.assertEqual(len(self.expected_by_id), 47)
        self.assertEqual(len(self.batch), 47)

        fixture_ids = {
            row["fixture_id"]
            for row in self.fixtures
        }

        self.assertEqual(
            fixture_ids,
            set(self.expected_by_id),
        )

        comparisons = 0

        for i, fixture in enumerate(self.fixtures):

            actual = self.batch.iloc[i]

            expected = self.expected_by_id[
                fixture["fixture_id"]
            ]

            # fixture_id and group are validation annotations,
            # not fields produced by the inference engine.
            for field, expected_value in expected.items():

                if field in {"fixture_id", "group"}:
                    continue

                # Identify failures using the fixture position
                # and field name, not historical message content.
                with self.subTest(
                    fixture=i,
                    field=field,
                ):

                    self.assertIn(
                        field,
                        actual.index,
                        msg=f"Missing output field: {field}",
                    )

                    self.assert_field_equal(
                        actual[field],
                        expected_value,
                        field,
                    )

                    comparisons += 1

        print(
            f"\nPublished prediction fields compared: "
            f"{comparisons:,}"
        )

    # ========================================================
    # 7. INFERENCE STATUS AND FAILURE SEMANTICS
    # ========================================================

    def test_inference_status_and_missingness(self):
        """
        Verify that unavailable inference is not No Steering.

        An invalid prompt or invalid/unavailable context
        cannot produce a valid behavioral classification.
        """

        valid_count = 0
        unavailable_count = 0

        for i, fixture in enumerate(self.fixtures):

            prediction = self.batch.iloc[i]

            with self.subTest(fixture=i):

                self.assertEqual(
                    prediction["inference_status"],
                    fixture["expected_status"],
                )

                if prediction["inference_status"] == "ok":

                    valid_count += 1

                    # Valid inference must produce all eight
                    # category decisions.
                    for label in self.engine.labels:

                        self.assertIn(
                            prediction[f"pred_{label}"],
                            (0, 1),
                        )

                else:

                    unavailable_count += 1

                    # Failed or invalid inputs must not acquire
                    # artificial negative classification labels.
                    for label in self.engine.labels:

                        self.assertTrue(
                            pd.isna(
                                prediction[f"pred_{label}"]
                            )
                        )

                    self.assertTrue(
                        pd.isna(prediction["no_steering"])
                    )

                    self.assertTrue(
                        pd.isna(
                            prediction["uncertain_no_steering"]
                        )
                    )

        print(f"\nValid inference fixtures: {valid_count}")
        print(f"Unavailable inference fixtures: {unavailable_count}")

    # ========================================================
    # 8. SINGLE-TURN VERSUS BATCH INFERENCE
    # ========================================================

    def test_single_turn_batch_parity(self):
        """
        Verify that predict_turn reproduces predict_batch.

        This matters because the deployed Companion processes
        one user submission at a time, whereas the historical
        research pipeline processed batches of observations.
        """

        comparisons = 0

        for i, fixture in enumerate(self.fixtures):

            # Explicitly supply all 29 numerical feature fields.
            #
            # Some synthetic fixtures intentionally contain
            # missing values. Preserve those values so the
            # single-turn input has the same feature contract
            # as the corresponding batch input.
            features = {
                name: fixture.get(name)
                for name in self.engine.numeric_features
            }

            # Preserve historical fixture identifiers using
            # the original inference interface.
            keys = {
                name: fixture.get(name)
                for name in self.engine.key_columns
            }

            # predict_turn forwards keys into predict_batch.
            # Include the fixture's explicit context availability
            # flag to preserve invalid-context test semantics.
            keys["context_available"] = fixture.get(
                "context_available"
            )

            # Run exactly the same frozen inference path that
            # the live application will eventually call.
            single = self.engine.predict_turn(
                user_prompt=fixture.get("user_prompt"),
                history=fixture.get("history_messages"),
                features=features,
                keys=keys,
            )

            batch_row = self.batch.iloc[i]

            # Compare all batch output fields against the
            # corresponding individual-turn output.
            for field in self.batch.columns:

                with self.subTest(
                    fixture=i,
                    field=field,
                ):

                    self.assertIn(field, single)

                    self.assert_field_equal(
                        single[field],
                        batch_row[field],
                        field,
                    )

                    comparisons += 1

            # predict_turn additionally provides a convenience
            # list of positively classified steering categories.
            expected_tactics = [
                label
                for label in self.engine.labels
                if (
                    pd.notna(batch_row[f"pred_{label}"])
                    and batch_row[f"pred_{label}"] == 1
                )
            ]

            with self.subTest(fixture=i, field="tactics"):

                self.assertEqual(
                    single["tactics"],
                    expected_tactics,
                )

        print(
            f"\nSingle-turn versus batch fields compared: "
            f"{comparisons:,}"
        )


# ============================================================
# 9. STANDALONE TEST EXECUTION
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)