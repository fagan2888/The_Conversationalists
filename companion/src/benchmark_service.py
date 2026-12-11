"""
Frozen historical steering benchmark lookup service.

HIGH-LEVEL OVERVIEW
-------------------
Provide the live Steering Companion with position-matched
historical reference statistics published by notebook 3.1.4.

DATA FLOW
---------
Frozen benchmark specification and manifest
        |
        v
Verified historical benchmark Parquet table
        |
        v
BenchmarkService
        |
        +--> Current steering profile comparison
        +--> Historical steering trajectories
        +--> Reference eligibility and support diagnostics
        +--> Optional QA inspection

SCIENTIFIC INVARIANTS
---------------------
- Use the original published estimates and eligibility flags.
- Match absolute task-relative user-turn positions.
- Never substitute another position or reference population.
- Distinguish missing references from ineligible references.
- Never interpret historical averages as optimal targets.
- Preserve empirical percentiles separately from confidence
  intervals around the historical mean.

This module performs no model inference, historical estimation,
recommendation selection, or Streamlit rendering.
"""

import hashlib
import json
import math

from pathlib import Path
from operator import index
from time import perf_counter

import pandas as pd

from .steering_profile import STEERING_LABELS


# ============================================================
# 1. FROZEN BENCHMARK CONTRACT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT
    / "data"
    / "local_artifacts"
    / "3.1.4"
    / "final"
)

BENCHMARK_VERSION = "turn-steering-benchmarks-1.0.0"

PRIMARY_REFERENCE = "Lower Aggravation"

REFERENCE_POPULATIONS = (
    "Lower Aggravation",
    "High Aggravation",
    "All Episodes",
)

# Explicit translation between classifier identifiers and the
# abbreviated tactic identifiers used by the benchmark table.

TACTIC_CODES = dict(zip(
    STEERING_LABELS,
    (
        "GOAL",
        "CTX",
        "REQ",
        "CLA",
        "REV",
        "APX",
        "VER",
        "CTM",
    ),
))

HISTORICAL_KEY = [
    "position",
    "tactic",
    "reference_population",
]

# Statistics exposed to the presentation layer only when
# the corresponding historical reference is eligible.

REFERENCE_FIELDS = (
    "mean_density",
    "median_density",
    "density_p10",
    "density_p25",
    "density_p75",
    "density_p90",
    "ci_lower_train",
    "ci_upper_train",
    "ci_width_train",
)


# ============================================================
# 2. PUBLICATION INTEGRITY
# ============================================================

def _read_json(path: Path) -> dict:
    """Load a published JSON research artifact."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def _verify_artifact(
    path: Path,
    manifest: dict,
) -> dict:
    """
    Verify one runtime artifact against its manifest entry.

    The 3.1.4 manifest stores artifacts in a list, unlike
    some earlier project publication manifests.

    Only files needed by this service are required locally.
    Research figures and detailed validation tables need
    not be distributed with the runtime application.
    """

    matches = [
        artifact
        for artifact in manifest["artifacts"]
        if artifact["filename"] == path.name
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Invalid manifest entry: {path.name}"
        )

    entry = matches[0]

    if path.stat().st_size != entry["size_bytes"]:

        raise ValueError(
            f"Artifact size mismatch: {path.name}"
        )

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != entry["sha256"]:

        raise ValueError(
            f"Artifact checksum mismatch: {path.name}"
        )

    return entry


def _optional_float(value):
    """Convert a published scalar while preserving missingness."""

    if pd.isna(value):

        return None

    value = float(value)

    if not math.isfinite(value):

        raise ValueError("Nonfinite benchmark statistic.")

    return value


# ============================================================
# 3. BENCHMARK SERVICE INITIALIZATION
# ============================================================

class BenchmarkService:
    """
    Read-only access to the frozen historical benchmark library.

    Validate the original publication before constructing an
    in-memory index for efficient reference lookups.

    Conversation-specific measurements never enter the
    cached historical reference resource.
    """

    def __init__(
        self,
        artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    ):

        start = perf_counter()

        self.artifact_dir = Path(artifact_dir).resolve()

        manifest_path = (
            self.artifact_dir
            / "turn_benchmark_manifest.json"
        )

        spec_path = (
            self.artifact_dir
            / "turn_benchmark_specification.json"
        )

        historical_path = (
            self.artifact_dir
            / "historical_steering_benchmarks.parquet"
        )

        self.manifest = _read_json(manifest_path)

        # Reject incompatible or incomplete publications.
        if (
            self.manifest["benchmark_version"]
                != BENCHMARK_VERSION
            or self.manifest["validation_passed"] is not True
        ):

            raise ValueError(
                "Incompatible benchmark publication."
            )

        _verify_artifact(
            spec_path,
            self.manifest,
        )

        entry = _verify_artifact(
            historical_path,
            self.manifest,
        )

        self.spec = _read_json(spec_path)

        self._validate_specification()

        historical = pd.read_parquet(
            historical_path
        )

        self._validate_table(
            historical,
            entry,
        )

        # Store an exact-key index. No interpolation or
        # nearest-neighbor reference matching is performed.
        self._references = {}

        for row in historical.to_dict(orient="records"):

            key = (
                row["position"],
                row["tactic"],
                row["reference_population"],
            )

            self._references[key] = row

        self.n_references = len(historical)

        self.n_eligible = int(
            historical["reference_eligible"].sum()
        )

        self.maximum_position = int(
            historical["position"].max()
        )

        self.initialization_ms = (
            perf_counter() - start
        ) * 1000


    # ========================================================
    # 4. VALIDATE THE SCIENTIFIC CONTRACT
    # ========================================================

    def _validate_specification(self):
        """Confirm the exact definitions expected by the app."""

        spec = self.spec

        taxonomy = spec["steering_taxonomy"]

        populations = spec[
            "historical_reference_populations"
        ]

        downstream = spec["downstream_usage"]

        criteria = spec["publication_criteria"]

        if (
            spec["benchmark_version"] != BENCHMARK_VERSION
            or taxonomy["labels"] != list(STEERING_LABELS)
            or taxonomy["tactic_mapping"] != TACTIC_CODES
            or taxonomy["multi_label"] is not True
            or taxonomy["no_steering_mask"] != 0
            or taxonomy["unavailable_prediction_mask"] != -1
            or set(populations["reference_populations"])
                != set(REFERENCE_POPULATIONS)
            or populations["primary_companion_reference"]
                != PRIMARY_REFERENCE
            or downstream["historical_lookup_key"]
                != HISTORICAL_KEY
            or downstream["historical_eligibility_flag"]
                != "reference_eligible"
            or criteria["minimum_parent_conversations"] != 100
            or criteria["historical_max_ci_width"] != 0.1
            or spec["analytical_population"][
                "reference_estimation_split"
            ] != "train"
        ):

            raise ValueError(
                "Unexpected benchmark measurement contract."
            )


    def _validate_table(self, frame, entry):
        """
        Validate dimensions, keys, publication identity,
        and eligible-reference statistical consistency.

        Retain ineligible rows for availability diagnostics.
        Do not promote them to operational references.
        """

        required_columns = set(
            HISTORICAL_KEY
            + list(REFERENCE_FIELDS)
            + [
                "benchmark_version",
                "phase3_split",
                "historical_episodes",
                "parent_conversations",
                "n_density_observations",
                "reference_eligible",
                "publication_status",
                "sample_supported_train",
                "precision_supported_train",
                "dev_reference_supported",
                "supported_and_precise_test",
            ]
        )

        if not required_columns.issubset(frame.columns):

            raise ValueError(
                "Required benchmark columns are missing."
            )

        if len(frame) != entry["rows"]:

            raise ValueError(
                "Benchmark row-count mismatch."
            )

        if set(frame.columns) != set(entry["schema"]):

            raise ValueError(
                "Benchmark schema mismatch."
            )

        if frame[HISTORICAL_KEY].isna().any().any():

            raise ValueError(
                "Missing historical benchmark key."
            )

        if frame.duplicated(HISTORICAL_KEY).any():

            raise ValueError(
                "Duplicate historical benchmark key."
            )

        if (
            set(frame["benchmark_version"])
                != {BENCHMARK_VERSION}
            or set(frame["phase3_split"]) != {"train"}
            or set(frame["tactic"])
                != set(TACTIC_CODES.values())
            or set(frame["reference_population"])
                != set(REFERENCE_POPULATIONS)
            or not pd.api.types.is_integer_dtype(
                frame["position"]
            )
            or frame["position"].lt(1).any()
        ):

            raise ValueError(
                "Unexpected historical reference identity."
            )

        eligibility = frame["reference_eligible"]

        if (
            eligibility.isna().any()
            or not pd.api.types.is_bool_dtype(
                eligibility.dtype
            )
        ):

            raise ValueError(
                "Invalid reference eligibility flags."
            )

        # The notebook publishes historical references using
        # Train sample-support and precision requirements.
        expected_eligibility = (
            frame["sample_supported_train"]
            & frame["precision_supported_train"]
        )

        if not eligibility.eq(expected_eligibility).all():

            raise ValueError(
                "Inconsistent historical eligibility."
            )

        eligible = frame.loc[eligibility]

        # Validate reference statistics only for eligible rows.
        # Ineligible rows may legitimately contain missing
        # estimates or insufficient historical support.
        statistics = eligible[list(REFERENCE_FIELDS)]

        if statistics.isna().any().any():

            raise ValueError(
                "Eligible reference has missing statistics."
            )

        if not (
            statistics.ge(0).all().all()
            and statistics.le(1).all().all()
        ):

            raise ValueError(
                "Historical density statistic outside [0, 1]."
            )

        percentiles = eligible[[
            "density_p10",
            "density_p25",
            "median_density",
            "density_p75",
            "density_p90",
        ]]

        if not (
            percentiles.diff(axis=1)
            .iloc[:, 1:]
            .ge(-1e-12)
            .all()
            .all()
        ):

            raise ValueError(
                "Historical percentiles are not ordered."
            )

        if (
            eligible["parent_conversations"].lt(100).any()
            or eligible["ci_width_train"]
                .gt(0.1 + 1e-12).any()
        ):

            raise ValueError(
                "Eligible benchmark violates publication criteria."
            )


    # ========================================================
    # 5. EXACT HISTORICAL REFERENCE LOOKUP
    # ========================================================

    def lookup(
        self,
        position: int,
        label: str,
        population: str = PRIMARY_REFERENCE,
    ) -> dict:
        """
        Retrieve one position-matched historical reference.

        Status values:
            eligible
            ineligible
            not_found

        Unsupported estimates are not exposed as usable chart
        values, even if they exist in the research table.
        """

        # Require a genuine integer position. Do not silently
        # truncate fractional task-turn positions.
        if isinstance(position, bool):

            raise ValueError("Invalid task position.")

        position = index(position)

        if position < 1:

            raise ValueError(
                "Task position must be positive."
            )

        if label not in TACTIC_CODES:

            raise ValueError(
                f"Unknown steering label: {label}"
            )

        if population not in REFERENCE_POPULATIONS:

            raise ValueError(
                f"Unknown reference population: {population}"
            )

        code = TACTIC_CODES[label]

        row = self._references.get((
            position,
            code,
            population,
        ))

        result = {
            "position": position,
            "label": label,
            "tactic": code,
            "reference_population": population,
            "benchmark_version": BENCHMARK_VERSION,
            "reference_eligible": False,
            "status": "not_found",
        }

        # Missing and ineligible references deliberately
        # retain None statistics rather than fabricated zeros.
        result.update({
            field: None
            for field in REFERENCE_FIELDS
        })

        if row is None:

            return result

        eligible = bool(
            row["reference_eligible"]
        )

        result.update({
            "reference_eligible": eligible,

            "status": (
                "eligible" if eligible else "ineligible"
            ),

            "historical_episodes":
                int(row["historical_episodes"]),

            "parent_conversations":
                int(row["parent_conversations"]),

            "n_density_observations":
                int(row["n_density_observations"]),

            "publication_status":
                row["publication_status"],

            "dev_reference_supported":
                bool(row["dev_reference_supported"]),

            "supported_and_precise_test":
                bool(row["supported_and_precise_test"]),
        })

        # Only eligible references enter the analytical
        # comparison and presentation layers.
        if eligible:

            result.update({
                field: _optional_float(row[field])
                for field in REFERENCE_FIELDS
            })

        return result


    # ========================================================
    # 6. CONSTRUCT PROFILE COMPARISONS
    # ========================================================

    def compare_profile(
        self,
        profile: dict,
        population: str = PRIMARY_REFERENCE,
    ) -> list[dict]:
        """
        Match all eight live cumulative tactic measurements
        to historical references at the same task position.

        Differences are descriptive observed-minus-reference
        quantities, not evidence of benefit or harm.
        """

        rows = []

        for label in STEERING_LABELS:

            reference = self.lookup(
                profile["position"],
                label,
                population,
            )

            measurement = profile["tactics"][label]

            observed = measurement["density"]

            historical = reference["mean_density"]

            rows.append({

                **reference,

                "observed_density": observed,

                "observed_count":
                    measurement["count"],

                "n_available_turns":
                    profile["n_available_turns"],

                "coverage": profile["coverage"],

                # Preserve missingness when either quantity
                # needed for comparison is unavailable.
                "density_difference": (
                    observed - historical
                    if observed is not None
                    and historical is not None
                    else None
                ),
            })

        return rows