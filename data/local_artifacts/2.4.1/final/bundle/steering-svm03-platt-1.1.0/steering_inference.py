"""Reproducible batch and live inference for frozen SVM-03."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

STATUS_OK = "ok"
STATUS_INVALID_INPUT = "invalid_input"
STATUS_INVALID_CONTEXT = "invalid_context"
STATUS_CONTEXT_UNAVAILABLE = "context_unavailable"
STATUS_FAILED = "failed"


def _sha256(path):
    """Hash a file in chunks so large fitted models need not enter memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cap_message(text, cap):
    """Keep the beginning and end of long history messages (2.1.1 rule)."""
    text = str(text)
    if len(text) <= cap:
        return text, False
    half = cap // 2
    return f"{text[:half]} … {text[-half:]}", True


def validate_history(history):
    """Prior context must consist of complete, oldest-first exchanges."""
    if history is None:
        return True, ""
    if isinstance(history, np.ndarray):
        history = list(history)
    if not isinstance(history, (list, tuple)):
        return False, "history must be a list of {role, content} messages"
    if len(history) % 2:
        return False, "history must contain complete user/assistant exchanges"
    for i, message in enumerate(history):
        if not isinstance(message, dict) or "role" not in message or "content" not in message:
            return False, f"message {i} lacks role/content"
        if message["role"] != ("user" if i % 2 == 0 else "assistant"):
            return False, f"message {i} breaks user/assistant alternation"
        if not isinstance(message["content"], str):
            return False, f"message {i} content is not text"
    return True, ""


def build_history(history, max_exchanges, char_budget, message_cap):
    """Use the original short-context formatting and truncation rules."""
    history = list(history if history is not None else [])
    exchanges = [(history[i]["content"], history[i + 1]["content"])
                 for i in range(0, len(history), 2)]
    if max_exchanges is None:
        candidates = exchanges
    elif max_exchanges == 0:
        candidates = []
    else:
        candidates = exchanges[-max_exchanges:]
    blocks, used, capped = [], 0, 0
    for user, assistant in reversed(candidates):
        user_text, user_capped = cap_message(user, message_cap)
        assistant_text, assistant_capped = cap_message(assistant, message_cap)
        block = f"[USER] {user_text}\n[ASSISTANT] {assistant_text}"
        if blocks and used + len(block) > char_budget:
            break
        blocks.append(block)
        used += len(block)
        capped += int(user_capped) + int(assistant_capped)
    return {"history_text": "\n".join(reversed(blocks)),
            "n_prior_available": len(exchanges), "n_prior_kept": len(blocks),
            "history_chars": used, "capped_messages": capped}


class SteeringInference:
    """One frozen implementation for individual and batch predictions."""

    def __init__(self, bundle_dir, verify=True):
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads(
            (self.bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8")
        )
        cfg = self.manifest["configuration"]

        if verify:
            # Verify the entire operating configuration, not just the model files.
            # Publication uses json.dumps(..., sort_keys=True) on JSON-safe values.
            digest = hashlib.sha256(
                json.dumps(cfg, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if digest != self.manifest["configuration_sha256"]:
                raise ValueError("Bundle operating-configuration checksum mismatch")

            for name, record in self.manifest["files"].items():
                path = self.bundle_dir / record["path"]
                if not path.is_file() or _sha256(path) != record["sha256"]:
                    raise ValueError(f"Missing or changed bundled component: {name}")

            frozen_path = self.bundle_dir / self.manifest["files"]["frozen_configuration"]["path"]
            frozen_manifest_path = self.bundle_dir / self.manifest["files"]["frozen_manifest"]["path"]
            if _sha256(frozen_path) != cfg["configuration_sha256"]:
                raise ValueError("Embedded 2.3.3 configuration checksum mismatch")
            if _sha256(frozen_manifest_path) != self.manifest["frozen_manifest_sha256"]:
                raise ValueError("Embedded 2.3.3 manifest checksum mismatch")
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            source_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
            if source_manifest["configuration_sha256"] != cfg["configuration_sha256"]:
                raise ValueError("Embedded frozen configuration and manifest disagree")
            if frozen["model_id"] != cfg["model_id"] or frozen["configuration_version"] != cfg["configuration_version"]:
                raise ValueError("Frozen model/configuration identity mismatch")
            for source_key, bundle_key in (
                ("labels", "labels"), ("thresholds", "thresholds"),
                ("probability_thresholds", "probability_thresholds"),
                ("calibration", "calibration"), ("uncertainty_policy", "uncertainty_policy"),
                ("context", "context"), ("numerical_features", "numeric_features"),
            ):
                if frozen[source_key] != cfg[bundle_key]:
                    raise ValueError(f"Bundled settings differ from frozen 2.3.3: {source_key}")

        self.config = cfg
        self.labels = list(cfg["labels"])
        self.thresholds = np.asarray([cfg["thresholds"][label] for label in self.labels], dtype=float)
        self.probability_thresholds = np.asarray(
            [cfg["probability_thresholds"][label] for label in self.labels], dtype=float
        )
        self.platt_a = np.asarray([cfg["calibration"][label]["a"] for label in self.labels], dtype=float)
        self.platt_b = np.asarray([cfg["calibration"][label]["b"] for label in self.labels], dtype=float)

        # The Platt slopes are positive; the two cutoff units must agree.
        if (not np.isfinite(self.platt_a).all() or not np.isfinite(self.platt_b).all()
                or not (self.platt_a > 0).all()
                or not ((self.probability_thresholds > 0) & (self.probability_thresholds < 1)).all()):
            raise ValueError("Invalid frozen Platt calibration or probability cutoffs")
        reconstructed_margin = (
            np.log(self.probability_thresholds / (1 - self.probability_thresholds))
            - self.platt_b
        ) / self.platt_a
        if not np.allclose(reconstructed_margin, self.thresholds, rtol=0, atol=1e-10):
            raise ValueError("Frozen probability/margin thresholds disagree")

        policy = cfg["uncertainty_policy"]
        required = {"scope": "predicted_no_steering_only", "action": "advisory_flag_only",
                    "distance_units": "calibrated_probability", "automatic_abstention": False,
                    "probability_band": 0.05,
                    "invalid_or_unavailable_input_is_not_no_steering": True}
        if any(policy.get(key) != value for key, value in required.items()):
            raise ValueError("Incompatible frozen uncertainty policy")
        self.probability_band = float(policy["probability_band"])
        self.uncertainty_policy = policy
        self.context = cfg["context"]
        self.numeric_features = list(cfg["numeric_features"])
        self.key_columns = list(cfg["key_columns"])
        self.output_fields = [field["name"] for field in cfg["output_fields"]]
        self.uses_history = self.context["window"] != "none"
        self.versions = {key: cfg[key] for key in (
            "model_id", "bundle_version", "schema_version", "taxonomy_version",
            "threshold_source", "calibration_status", "configuration_version",
            "configuration_sha256")}

        # Load exactly the fitted objects stored in the sealed bundle.
        self.preprocessor = joblib.load(
            self.bundle_dir / self.manifest["files"]["preprocessor"]["path"]
        )
        self.model = joblib.load(self.bundle_dir / self.manifest["files"]["model"]["path"])

    def predict_batch(self, records):
        """Return one prediction per record; invalid inputs remain unclassified."""
        frame = pd.DataFrame(records).reset_index(drop=True)

        # Filtering may legitimately yield zero records; preserve the schema.
        if frame.empty:
            return pd.DataFrame({field["name"]: pd.Series(dtype=field["dtype"])
                                 for field in self.config["output_fields"]})

        n, k = len(frame), len(self.labels)
        status = np.full(n, STATUS_OK, dtype=object)
        reason = np.full(n, "", dtype=object)

        # 1. Validate the current prompt and completed conversation history.
        prompts = frame["user_prompt"] if "user_prompt" in frame else pd.Series([None] * n)
        valid_prompt = prompts.map(lambda p: isinstance(p, str) and bool(p.strip())).to_numpy(dtype=bool)
        status[~valid_prompt] = STATUS_INVALID_INPUT
        reason[~valid_prompt] = "user_prompt must be non-empty text"
        available = (frame["context_available"].astype(object)
                     .where(frame["context_available"].notna(), True).astype(bool).to_numpy()
                     if "context_available" in frame else np.ones(n, dtype=bool))
        histories = frame["history_messages"] if "history_messages" in frame else pd.Series([None] * n)
        empty_context = {"history_text": "", "n_prior_available": np.nan,
                         "n_prior_kept": np.nan, "history_chars": np.nan,
                         "capped_messages": np.nan}
        context_rows = []
        for i in range(n):
            if status[i] != STATUS_OK:
                context_rows.append(empty_context.copy())
                continue
            if not available[i]:
                status[i], reason[i] = STATUS_CONTEXT_UNAVAILABLE, "conversation history unavailable"
                context_rows.append(empty_context.copy())
                continue
            history = histories.iloc[i]
            if isinstance(history, np.ndarray):
                history = list(history)
            elif isinstance(history, float) and np.isnan(history):
                history = None
            ok, why = validate_history(history)
            if not ok:
                status[i], reason[i] = STATUS_INVALID_CONTEXT, why
                context_rows.append(empty_context.copy())
                continue
            context_rows.append(build_history(history, self.context["max_exchanges"],
                                              self.context["char_budget"], self.context["message_cap"]))
        context = pd.DataFrame(context_rows)

        # 2. Assemble 29 ordered numerical features. The original fitted
        # preprocessor, not this module, performs missing-value imputation.
        features = pd.DataFrame(index=frame.index)
        supplied = 0
        for column in self.numeric_features:
            if column in frame:
                supplied += 1
                features[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
                if column == "n_prior_exchanges":
                    features[column] = features[column].fillna(
                        pd.to_numeric(context["n_prior_available"], errors="coerce"))
            elif column == "n_prior_exchanges":
                features[column] = pd.to_numeric(context["n_prior_available"], errors="coerce")
            else:
                features[column] = np.nan
        features = features.replace([np.inf, -np.inf], np.nan)
        model_input = features.assign(
            user_prompt=prompts.where(valid_prompt, "").astype(str).to_numpy(),
            history_text=context["history_text"].fillna("").astype(str).to_numpy(),
        )

        # 3. Score all valid examples with the original preprocessor/SVM.
        scores = np.full((n, k), np.nan, dtype=float)
        valid = status == STATUS_OK
        if valid.any():
            try:
                X = self.preprocessor.transform(model_input.loc[valid])
                margins = np.asarray(self.model.decision_function(X), dtype=float)
                if margins.shape != (int(valid.sum()), k):
                    raise ValueError(f"Unexpected SVM score shape: {margins.shape}")
                scores[valid] = margins
            except Exception as error:
                status[valid] = STATUS_FAILED
                reason[valid] = f"{type(error).__name__}: {error}"
        bad_scores = (status == STATUS_OK) & ~np.isfinite(scores).all(axis=1)
        status[bad_scores] = STATUS_FAILED
        reason[bad_scores] = "SVM returned non-finite margins"
        decided = status == STATUS_OK

        # 4. Apply frozen Platt transformations, then check both equivalent
        # threshold representations. No cutoffs are learned during inference.
        probabilities = expit(scores * self.platt_a[None, :] + self.platt_b[None, :])
        margin_decisions = scores >= self.thresholds[None, :]
        prob_decisions = probabilities >= self.probability_thresholds[None, :]
        if not np.array_equal(margin_decisions[decided], prob_decisions[decided]):
            raise ValueError("Margin/probability classification mismatch")
        predictions = np.where(decided[:, None], margin_decisions.astype(float), np.nan)
        n_tactics = np.where(decided, np.nansum(predictions, axis=1), np.nan)

        # 5. Advisory uncertainty is defined ONLY for valid No Steering.
        no_steering = decided & (n_tactics == 0)
        near = np.abs(probabilities - self.probability_thresholds[None, :]) <= self.probability_band
        uncertain_no_steering = no_steering & near.any(axis=1)
        label_advisory = np.where(decided[:, None], no_steering[:, None] & near, np.nan)
        n_uncertain = np.where(decided, np.nansum(label_advisory, axis=1), np.nan)

        # 6. Keep the original output contract plus explicit advisory and
        # frozen-configuration provenance. Never label failures No Steering.
        out = pd.DataFrame({c: frame[c] for c in self.key_columns if c in frame})
        out["inference_status"] = status
        out["status_reason"] = reason
        for j, label in enumerate(self.labels):
            out[f"score_{label}"] = scores[:, j]
            out[f"prob_{label}"] = probabilities[:, j]
            out[f"pred_{label}"] = pd.array(predictions[:, j], dtype="Float64").astype("Int8")
            out[f"uncertain_{label}"] = pd.array(label_advisory[:, j], dtype="Float64").astype("boolean")
        out["n_tactics"] = pd.array(n_tactics, dtype="Float64").astype("Int8")
        out["tactic_cardinality"] = pd.Series(np.select(
            [~decided, n_tactics == 0, n_tactics == 1],
            ["unavailable", "none", "single"], default="multiple"), dtype="string")
        out["no_steering"] = pd.array(np.where(decided, no_steering, np.nan),
                                      dtype="Float64").astype("boolean")
        out["uncertain_no_steering"] = pd.array(np.where(decided, uncertain_no_steering, np.nan),
                                                dtype="Float64").astype("boolean")
        out["n_uncertain"] = pd.array(n_uncertain, dtype="Float64").astype("Int8")
        out["low_confidence"] = out["uncertain_no_steering"].copy()  # compatibility alias
        out["abstain"] = False  # scoring failures use inference_status, not abstention
        out["confident_decision"] = decided & ~uncertain_no_steering
        out["context_window"] = self.context["window"]
        for name, dtype in (("n_prior_available", "Int16"), ("n_prior_kept", "Int16"),
                            ("history_chars", "Int32"), ("capped_messages", "Int16")):
            out[name] = pd.array(context[name], dtype="Float64").astype(dtype)
        out["context_truncated"] = pd.array(np.where(
            context["n_prior_available"].notna(),
            (context["n_prior_kept"] < context["n_prior_available"])
            | (context["capped_messages"] > 0), np.nan), dtype="Float64").astype("boolean")
        out["feature_columns_supplied"] = np.int16(supplied)
        out["numeric_features_missing"] = features.isna().sum(axis=1).astype("int16").to_numpy()
        for key, value in self.versions.items():
            out[key] = value
        return out[[c for c in self.output_fields if c in out]
                   + [c for c in out if c not in self.output_fields]]

    def predict_turn(self, user_prompt, history=None, features=None, keys=None):
        """Single-turn inference delegates to the batch path for parity."""
        record = {"user_prompt": user_prompt, "history_messages": history}
        record.update(features or {})
        record.update(keys or {})
        row = self.predict_batch([record]).iloc[0].to_dict()
        row["tactics"] = [label for label in self.labels
                          if pd.notna(row[f"pred_{label}"]) and row[f"pred_{label}"] == 1]
        return row
