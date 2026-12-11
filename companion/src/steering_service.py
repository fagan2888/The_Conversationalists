"""
Live steering inference orchestration service.

HIGH-LEVEL OVERVIEW
-------------------
This module connects the application's conversation state to
the frozen research classifier.

Whenever a user submits a prompt, the service:

    1. Identifies the current analytical turn.
    2. Retrieves preceding exchanges from the same task.
    3. Calculates the 29 numerical behavioral features.
    4. Passes the original prompt, history, and features
       to the frozen SVM-03 inference pipeline.
    5. Returns steering predictions and technical diagnostics.

DATA FLOW
---------
conversation_state.py
        |
        v
steering_service.py
        |
        +--> behavioral_features.py
        |        Calculates numerical measurements.
        |
        +--> Frozen steering_inference.py
        |        Performs preprocessing and classification.
        |
        v
Steering predictions and QA diagnostics

DESIGN PRINCIPLES
-----------------
- Load the fitted classifier once and reuse it.
- Never retrain or modify the frozen research artifacts.
- Classify before the current assistant response is generated.
- Restrict analytical context to the current task.
- Preserve intermediate results for optional QA inspection.
- Remain independent of Streamlit and the hosted LLM.
"""

import importlib.util
import sys
import warnings

from pathlib import Path
from time import perf_counter

from sklearn.exceptions import InconsistentVersionWarning

from .behavioral_features import features_for_turn


# ============================================================
# 1. FROZEN RESEARCH ARTIFACT LOCATION
# ============================================================

# Resolve paths relative to the repository root so inference
# does not depend on the terminal's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Development-stage artifact location.
# The approved runtime bundle will eventually be promoted
# into the application's deployment assets.
DEFAULT_BUNDLE_DIR = (
    PROJECT_ROOT
    / "data"
    / "local_artifacts"
    / "2.4.1"
    / "final"
    / "bundle"
    / "steering-svm03-platt-1.1.0"
)


# ============================================================
# 2. LOAD THE ORIGINAL INFERENCE IMPLEMENTATION
# ============================================================

def load_frozen_module(bundle_dir: Path):
    """
    Import the original steering inference module.

    The published module is loaded directly from its bundle.
    This avoids duplicating or rewriting validated research
    logic and preserves the original file checksums.

    Only trusted research bundles should be loaded because
    Python source and serialized models can execute code.
    """

    module_path = bundle_dir / "steering_inference.py"

    if not module_path.is_file():
        raise FileNotFoundError(
            f"Frozen inference module not found: {module_path}"
        )

    # Use a distinct import identity to avoid confusion with
    # application-specific analytical modules.
    module_name = "_companion_frozen_steering"

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to import frozen steering inference."
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# 3. LIVE STEERING SERVICE
# ============================================================

class SteeringService:
    """
    Application-facing interface to the frozen SVM classifier.

    Initialization loads the fitted model and preprocessor.

    Subsequent calls classify individual user turns without
    repeatedly deserializing these fitted research objects.

    This class does not manage conversation state, render UI
    elements, or generate conversational LLM responses.
    """

    def __init__(
        self,
        bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    ):
        """
        Initialize and verify the frozen classifier.

        Parameters
        ----------
        bundle_dir : Path
            Directory containing the published inference bundle.

        Raises
        ------
        An initialization error if required artifacts are missing,
        integrity checks fail, or model deserialization fails.
        """

        self.bundle_dir = Path(bundle_dir).resolve()

        start = perf_counter()

        # Import the validated research implementation.
        module = load_frozen_module(self.bundle_dir)

        # Retain the original context formatter for QA diagnostics.
        # This reproduces the same short-context formatting applied
        # internally by the frozen classifier.
        self._build_history = module.build_history

        # Reject scikit-learn serialization version mismatches
        # rather than silently accepting potentially altered
        # inference behavior.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                InconsistentVersionWarning,
            )

            # The original implementation verifies component
            # hashes and the frozen operating configuration
            # before loading fitted model objects.
            self.engine = module.SteeringInference(
                bundle_dir=self.bundle_dir,
                verify=True,
            )

        # Retain initialization timing for development diagnostics.
        # This cost should occur once, not on every user turn.
        self.initialization_ms = (
            perf_counter() - start
        ) * 1000


    # ========================================================
    # 4. CLASSIFY AN INDIVIDUAL APPLICATION TURN
    # ========================================================

    def analyze_turn(
        self,
        state: dict,
        turn_id: str,
    ) -> dict:
        """
        Classify steering behavior for a selected user turn.

        Parameters
        ----------
        state : dict
            Application conversation state containing chronological
            user-assistant exchanges.

        turn_id : str
            Stable identifier of the user turn to classify.

        Returns
        -------
        dict
            Numerical features, inference results, context
            identifiers, and component-level timing measurements.

        Notes
        -----
        The original prompt is not modified.

        The target assistant response and subsequent exchanges
        are excluded, even when retrospectively analyzing a
        completed conversation.

        This function does not mutate application state. The
        calling application is responsible for retaining the result.

        Failed inference must not be treated as No Steering.
        """

        total_start = perf_counter()

        # ----------------------------------------------------
        # 4.1 Extract numerical behavioral features
        # ----------------------------------------------------

        feature_start = perf_counter()

        # The existing feature adapter validates task boundaries,
        # preceding exchange status, and task-relative ordering.
        #
        # It also excludes the target assistant response and
        # all subsequent exchanges.
        features = features_for_turn(
            state,
            turn_id,
        )

        feature_ms = (
            perf_counter() - feature_start
        ) * 1000

        # Ensure the extractor still conforms to the frozen
        # numerical input contract.
        if list(features) != self.engine.numeric_features:

            raise ValueError(
                "Live feature schema differs from "
                "the frozen classifier schema."
            )

        # ----------------------------------------------------
        # 4.2 Construct prediction-time textual context
        # ----------------------------------------------------

        context_start = perf_counter()

        # Locate the target exchange using its stable identity.
        target_index = next(
            i
            for i, turn in enumerate(state["turns"])
            if turn["turn_id"] == turn_id
        )

        target = state["turns"][target_index]

        # Restrict context to preceding exchanges belonging
        # to the target's analytical task.
        prior_turns = [
            turn
            for turn in state["turns"][:target_index]
            if turn["task_id"] == target["task_id"]
        ]

        # Convert application turn records into the original
        # classifier's alternating role/content message format.
        history = []

        for turn in prior_turns:

            history.append({
                "role": "user",
                "content": turn["user_prompt"],
            })

            history.append({
                "role": "assistant",
                "content": turn["assistant_response"],
            })

        # Capture the formatted prediction context at inference time.
        # Use the original research formatter and frozen configuration
        # rather than implementing a second context-truncation policy.
        context_snapshot = self._build_history(
            history,
            self.engine.context["max_exchanges"],
            self.engine.context["char_budget"],
            self.engine.context["message_cap"],
        )

        # The frozen classifier applies its own short-context
        # window and truncation rules.
        #
        # Do not truncate history here: the classifier also
        # needs the full count of available prior exchanges.

        context_ms = (
            perf_counter() - context_start
        ) * 1000

        # ----------------------------------------------------
        # 4.3 Execute frozen steering inference
        # ----------------------------------------------------

        inference_start = perf_counter()

        prediction = self.engine.predict_turn(

            # Preserve the original user-submitted text.
            user_prompt=target["user_prompt"],

            # Supply eligible prior textual context.
            history=history,

            # Supply all 29 numerical measurements.
            features=features,

            # Map application identities to the existing
            # research inference output schema.
            #
            # HF_conversation_id is a legacy field name.
            # Here it carries our application conversation ID.
            keys={
                "HF_conversation_id": state["conversation_id"],
                "episode_id": target["task_id"],
                "turn_id": turn_id,
            },
        )

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        # ----------------------------------------------------
        # 4.4 Package predictions and QA diagnostics
        # ----------------------------------------------------

        # Retain the exact numerical inputs and classifier
        # outputs used during this inference attempt.
        #
        # Store prior turn identifiers instead of duplicating
        # the complete historical transcript for every turn.
        # The QA interface can retrieve those messages from
        # the existing in-memory conversation state.
        return {

            # Stable analytical identity.
            "turn_id": turn_id,
            "task_id": target["task_id"],
            "task_position": target["task_position"],

            # Eligible prior exchanges.
            "prior_turn_ids": [
                turn["turn_id"]
                for turn in prior_turns
            ],

            # Exact numerical classifier inputs.
            "features": features,

            # Retain the formatted textual context for later QA inspection.
            # This uses the same deterministic formatter as frozen inference.
            "context_snapshot": context_snapshot,

            # Retain the original category-specific classification thresholds.
            # The QA interface can compare these against the calibrated
            # probabilities without loading the model or performing inference.
            "thresholds": {
                label: float(threshold)
                for label, threshold in zip(
                    self.engine.labels,
                    self.engine.probability_thresholds,
                )
            },

            # One-time initialization cost, not a per-turn inference cost.
            "initialization_ms": self.initialization_ms,

            # Complete frozen inference output, including
            # margins, probabilities, decisions, uncertainty,
            # context diagnostics, and model provenance.
            "prediction": prediction,

            # Component-level elapsed durations.
            "timing_ms": {
                "feature_extraction": feature_ms,
                "context_construction": context_ms,
                "steering_inference": inference_ms,
                "total": (
                    perf_counter() - total_start
                ) * 1000,
            },
        }