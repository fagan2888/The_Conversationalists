"""
Live expressed-dissatisfaction (DSAT) inference.

HIGH-LEVEL OVERVIEW
-------------------
This module connects live conversational state to the frozen
FBK-03 detector developed in research notebook 2.5.1.

For each submitted user prompt:

    1. Locate the target turn and its task-relative history.
    2. Retrieve the current prompt and preceding assistant response.
    3. Execute the original fitted TF-IDF/logistic regression pipeline.
    4. Apply the frozen detection and uncertainty thresholds.
    5. Return the score, decision, provenance, and QA diagnostics.

DATA FLOW
---------
conversation_state.py
        |
        v
dsat_service.py
        |
        +--> Frozen FBK-03 detector
        |
        v
DSAT score and decision
        |
        +--> aggravation.py
        +--> Companion UI and QA diagnostics

SCIENTIFIC SCOPE
----------------
DSAT detects expressions of dissatisfaction in conversational text.
It does not establish actual user satisfaction or emotional state.

The signal is approved for restricted use because human-validated
precision passed its gate, but recall did not.

SAT and Flow remain unavailable and are not inferred here.
"""

import hashlib
import json
import math
import warnings

from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from sklearn.exceptions import InconsistentVersionWarning


# ============================================================
# 1. FROZEN RESEARCH ARTIFACTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ARTIFACT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "local_artifacts"
    / "2.5.1"
    / "final"
)

DETECTOR_VERSION = "feedback-detectors-1.0.0"

MODEL_ID = "FBK-03"

# These are the exact input columns used to fit the detector.
# Do not concatenate the two fields or independently tokenize them.
INPUT_COLUMNS = [
    "user_prompt",
    "previous_response",
]


# ============================================================
# 2. ARTIFACT VERIFICATION
# ============================================================

def _sha256(path: Path) -> str:
    """
    Calculate a file checksum for publication integrity checks.

    Read in chunks to avoid unnecessary model-sized memory allocations.
    """

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    """Read a published research configuration or manifest."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ============================================================
# 3. DETECTOR DECISION RULES
# ============================================================

def classify_dsat(
    score: float,
    threshold: float,
    uncertainty_half_width: float,
) -> dict:
    """
    Apply the exact decision rules published in notebook 2.5.1.

    Detection uses an inclusive threshold (score >= threshold).

    Uncertainty uses a strict distance comparison:
    abs(score - threshold) < uncertainty_half_width.

    Uncertainty is advisory. It does not erase the classification
    or prevent the continuous score from entering Aggravation.
    """

    if not math.isfinite(score) or not 0 <= score <= 1:

        raise ValueError(
            "DSAT detector returned an invalid probability."
        )

    return {
        "dsat_score": float(score),
        "dsat_pred": bool(score >= threshold),
        "dsat_uncertain": bool(
            abs(score - threshold) < uncertainty_half_width
        ),
    }


# ============================================================
# 4. PREDICTION-TIME CONTEXT
# ============================================================

def dsat_inputs_for_turn(
    state: dict,
    turn_id: str,
) -> dict:
    """
    Retrieve the two raw text inputs for one analytical turn.

    Context is restricted to the target's own task. The target
    assistant response and all subsequent exchanges are excluded.

    The original historical detector scores first turns using
    an empty string for the previous assistant response.
    """

    turns = state["turns"]

    # Locate the target by stable identity rather than assuming
    # the most recent exchange is always the one being inspected.
    for index, target in enumerate(turns):

        if target["turn_id"] == turn_id:
            break

    else:

        raise ValueError("Target turn not found.")

    prior = [
        turn
        for turn in turns[:index]
        if turn["task_id"] == target["task_id"]
    ]

    # Preserve chronological task structure. Do not silently
    # skip an unresolved or missing preceding exchange.
    if any(turn["status"] != "complete" for turn in prior):

        raise ValueError(
            "Prior task history contains an unresolved exchange."
        )

    if [
        turn["task_position"] for turn in prior
    ] != list(range(1, len(prior) + 1)):

        raise ValueError(
            "Prior task positions are not contiguous."
        )

    if target["task_position"] != len(prior) + 1:

        raise ValueError(
            "Target task position is inconsistent."
        )

    prompt = target["user_prompt"]

    if not isinstance(prompt, str) or not prompt.strip():

        raise ValueError(
            "Current prompt must contain nonempty text."
        )

    # Opening turns deliberately use an empty preceding response.
    # Never borrow a response from an earlier analytical task.
    previous_response = ""
    previous_turn_id = None

    if prior:

        previous_response = prior[-1]["assistant_response"]
        previous_turn_id = prior[-1]["turn_id"]

        # The live application should retain the actual completed
        # response. An unexpected missing response is an integrity
        # problem, not an ordinary task-opening condition.
        if not isinstance(previous_response, str):

            raise ValueError(
                "Completed exchange lacks a valid assistant response."
            )

    return {
        "turn_id": turn_id,
        "task_id": target["task_id"],
        "task_position": target["task_position"],
        "previous_turn_id": previous_turn_id,
        "user_prompt": prompt,
        "previous_response": previous_response,
    }


# ============================================================
# 5. LIVE DSAT INFERENCE SERVICE
# ============================================================

class DSATService:
    """
    Load and reuse the frozen expressed-dissatisfaction detector.

    Like SteeringService, this class is independent of Streamlit
    and the hosted conversational LLM.

    Initialization verifies the required published artifacts.
    Subsequent calls execute the existing fitted model.
    """

    def __init__(
        self,
        artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    ):
        """Verify the configuration and deserialize the detector."""

        start = perf_counter()

        self.artifact_root = Path(artifact_root).resolve()

        detector_dir = (
            self.artifact_root
            / "detectors"
            / DETECTOR_VERSION
        )

        config_path = (
            detector_dir / "detector_configuration.json"
        )

        model_path = (
            detector_dir / "dsat_detector.joblib"
        )

        manifest_path = (
            self.artifact_root
            / "predictions"
            / "feedback_predictions_manifest.json"
        )

        self.manifest = _read_json(manifest_path)

        # Verify the required runtime files against their
        # original publication hashes before deserialization.
        #
        # The full historical prediction corpus, SAT model,
        # and research figures are not required at runtime.
        for path in (config_path, model_path):

            expected = self.manifest["artifacts"][
                path.name
            ]["sha256"]

            if _sha256(path) != expected:

                raise ValueError(
                    f"DSAT artifact checksum mismatch: {path.name}"
                )

        self.config = _read_json(config_path)

        # Check the approved research configuration rather than
        # silently accepting a different detector or signal.
        if (
            self.config["detector_version"] != DETECTOR_VERSION
            or self.manifest["detector_version"] != DETECTOR_VERSION
            or self.config["inputs"] != INPUT_COLUMNS
            or self.config["readiness"]["dsat"] != "restrict"
            or self.config["signal_method"]["dsat"] != "detector_optimized"
            or self.config["readiness"]["sat"] != "reject"
        ):

            raise ValueError(
                "Incompatible feedback detector configuration."
            )

        operating_point = self.config["thresholds"]["dsat"]

        self.threshold = float(
            self.config["signal_threshold"]["dsat"]
        )

        self.uncertainty_half_width = float(
            self.config["uncertainty_half_width"]
        )

        # Explicitly preserve the selected FBK-03 operating point.
        if (
            operating_point["config_id"] != MODEL_ID
            or self.threshold != 0.2
            or operating_point["threshold"] != self.threshold
            or self.uncertainty_half_width != 0.1
            or self.manifest["signal_threshold"]["dsat"] != self.threshold
            or self.manifest["signal_status"]["dsat"] != "restricted"
        ):

            raise ValueError(
                "Unexpected DSAT operating configuration."
            )

        # Only deserialize trusted, verified research artifacts.
        # Reject incompatible scikit-learn serialization versions.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                InconsistentVersionWarning,
            )

            self.model = joblib.load(model_path)

        # The original notebook used predict_proba(... )[:, 1].
        # Confirm that column 1 actually represents class 1.
        if list(self.model.classes_) != [0, 1]:

            raise ValueError(
                "Unexpected DSAT detector class ordering."
            )

        self.initialization_ms = (
            perf_counter() - start
        ) * 1000


    # ========================================================
    # 6. CLASSIFY ONE USER TURN
    # ========================================================

    def analyze_turn(
        self,
        state: dict,
        turn_id: str,
    ) -> dict:
        """
        Generate a prediction-time DSAT measurement.

        Return the original model outputs and diagnostics
        without modifying conversation state.

        Invalid context or inference errors raise exceptions.
        The application must record these as unavailable,
        never as confirmed negative DSAT observations.
        """

        total_start = perf_counter()

        # ----------------------------------------------------
        # 6.1 Retrieve the original text inputs
        # ----------------------------------------------------

        context_start = perf_counter()

        context = dsat_inputs_for_turn(
            state,
            turn_id,
        )

        # The fitted ColumnTransformer expects a DataFrame with
        # these two named columns, not an arbitrary text string.
        model_input = pd.DataFrame(
            [{
                "user_prompt": context["user_prompt"],
                "previous_response": context["previous_response"],
            }],
            columns=INPUT_COLUMNS,
        )

        context_ms = (
            perf_counter() - context_start
        ) * 1000

        # ----------------------------------------------------
        # 6.2 Execute the original fitted pipeline
        # ----------------------------------------------------

        inference_start = perf_counter()

        probabilities = self.model.predict_proba(
            model_input
        )

        if probabilities.shape != (1, 2):

            raise ValueError(
                "Unexpected DSAT probability output shape."
            )

        score = float(probabilities[0, 1])

        decision = classify_dsat(
            score,
            self.threshold,
            self.uncertainty_half_width,
        )

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        # ----------------------------------------------------
        # 6.3 Capture results and QA diagnostics
        # ----------------------------------------------------

        return {
            "turn_id": turn_id,
            "task_id": context["task_id"],
            "task_position": context["task_position"],

            # Separate technical availability from the
            # scientific readiness of the underlying signal.
            "inference_status": "ok",
            "dsat_status": "restricted",
            "dsat_method": "detector_optimized",

            **decision,

            # Frozen operating configuration.
            "model_id": MODEL_ID,
            "detector_version": DETECTOR_VERSION,
            "threshold": self.threshold,
            "uncertainty_half_width":
                self.uncertainty_half_width,

            # Preserve the actual inputs used by this attempt.
            # The QA view will read these stored values.
            "input_snapshot": context,

            "initialization_ms": self.initialization_ms,

            "timing_ms": {
                "context_construction": context_ms,
                "detector_inference": inference_ms,
                "total": (
                    perf_counter() - total_start
                ) * 1000,
            },
        }