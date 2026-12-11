"""Frozen recommendation policy: notebook 3.4.2, replayed in 3.4.3.

HIGH-LEVEL OVERVIEW
-------------------
Data flow: classified tactic bitmasks -> task state -> rule eligibility
-> candidate selection -> separately recorded display history.

Turn 0 uses the published opening policy.
Each engine belongs to one task.

No notebook, historical dialogue, Streamlit or LLM is needed at runtime.
"""

from copy import deepcopy
from math import isfinite
from operator import index
from pathlib import Path

import hashlib
import json
import random

import numpy as np


SEED = 55
PRIMARY_POOL_SIZE = 3
PRIMARY_POLICY_SEED = 55

ENGINE_VERSION = "steering-recommendation-engine-2.1.0"
OPERATIONAL_SCHEMA_VERSION = "2.1"

DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[2]
    / "data/local_artifacts/3.4.2/final"
)


# ============================================================
# EXP-02.02A | Construct State and Recognize Sequences
# ============================================================

# Source: 3.4.2 / ENG-01.01
# The tactic order determines the meaning of every bit in a classified turn.
def decode_tactic_bitmask(bitmask, tactic_order):
    bitmask = index(bitmask)
    maximum_bitmask = (1 << len(tactic_order)) - 1
    if not 0 <= bitmask <= maximum_bitmask:
        raise ValueError(f"Invalid steering bitmask: {bitmask}")
    return tuple(
        tactic for i, tactic in enumerate(tactic_order)
        if bitmask & (1 << i)
    )


def encode_tactics(tactics, tactic_order):
    tactic_bits = {tactic: 1 << i for i, tactic in enumerate(tactic_order)}
    bitmask = 0
    for tactic in tactics:
        bitmask |= tactic_bits[tactic]
    return bitmask


class ConversationalState:
    """Maintain the classified steering history of one task."""

    def __init__(self, tactic_order):
        self.tactic_order = tuple(tactic_order)
        self.tactic_bits = {
            tactic: 1 << i for i, tactic in enumerate(self.tactic_order)
        }
        self.reset()

    def reset(self):
        self.position = 0
        self.history = []
        self.current_bitmask = None
        self.current_tactics = ()
        self.uncertain_no_steering = False
        self.counts = {tactic: 0 for tactic in self.tactic_order}
        self.current_runs = {tactic: 0 for tactic in self.tactic_order}
        self.last_occurrences = {tactic: None for tactic in self.tactic_order}

    def advance(self, bitmask, *, position=None, uncertain_no_steering=False):
        bitmask = index(bitmask)
        current_tactics = decode_tactic_bitmask(bitmask, self.tactic_order)
        next_position = self.position + 1
        if position is not None and position != next_position:
            raise ValueError(f"Expected task position {next_position}, received {position}.")
        if uncertain_no_steering and bitmask != 0:
            raise ValueError("Uncertain No Steering requires a zero bitmask.")

        self.position = next_position
        self.current_bitmask = bitmask
        self.current_tactics = current_tactics
        self.uncertain_no_steering = bool(uncertain_no_steering)
        self.history.append(bitmask)

        # An absent tactic ends its current run and preserves its cumulative count.
        for tactic in self.tactic_order:
            present = bool(bitmask & self.tactic_bits[tactic])
            if present:
                self.counts[tactic] += 1
                self.current_runs[tactic] += 1
                self.last_occurrences[tactic] = self.position
            else:
                self.current_runs[tactic] = 0
        return self

    @property
    def current_presence(self):
        return {t: t in self.current_tactics for t in self.tactic_order}

    @property
    def historical_presence(self):
        return {t: self.counts[t] > 0 for t in self.tactic_order}

    @property
    def densities(self):
        return {
            t: self.counts[t] / self.position if self.position > 0 else None
            for t in self.tactic_order
        }

    @property
    def turns_since_last(self):
        return {
            t: self.position - self.last_occurrences[t]
            if self.last_occurrences[t] is not None else None
            for t in self.tactic_order
        }

    @property
    def no_steering(self):
        return self.current_bitmask == 0

    @property
    def previous_bitmask(self):
        return self.history[-2] if len(self.history) >= 2 else None

    def snapshot(self):
        return {
            "position": self.position,
            "tactic_bitmask": self.current_bitmask,
            "current_tactics": self.current_tactics,
            "previous_bitmask": self.previous_bitmask,
            "history": tuple(self.history),
            "no_steering": self.no_steering,
            "uncertain_no_steering": self.uncertain_no_steering,
            "current_presence": self.current_presence,
            "historical_presence": self.historical_presence,
            "counts": self.counts.copy(),
            "densities": self.densities,
            "current_runs": self.current_runs.copy(),
            "last_occurrences": self.last_occurrences.copy(),
            "turns_since_last": self.turns_since_last,
        }


# Source: 3.4.2 / ENG-01.02
# Compile the published sequence conditions once when the engine starts.
def compile_sequence_definition(record, tactic_order):
    conditions = record["conditions"]
    target_mask = encode_tactics(
        record["proposed_next_action"]["required_tactics"], tactic_order
    )
    if record["pattern_family"] == "Adjacent transition":
        antecedent_masks = (
            encode_tactics([conditions["current_turn_contains"]], tactic_order),
        )
        max_gap = 0
        allow_pending = False
    elif record["pattern_family"] == "Sequential motif":
        assert conditions["matching_policy"] == "required_tactic_subset"
        antecedent_masks = tuple(conditions["antecedent_masks"])
        max_gap = conditions["max_gap"]
        allow_pending = conditions["uncompleted_previous_turn_antecedent_allowed"]
    else:
        raise ValueError(f"Unsupported pattern family: {record['pattern_family']}")

    return {
        "candidate_id": record["candidate_id"],
        "pattern": record["pattern"],
        "pattern_family": record["pattern_family"],
        "antecedent_masks": antecedent_masks,
        "target_mask": target_mask,
        "max_gap": max_gap,
        "allow_pending": allow_pending,
    }


def contains_required_tactics(observed_mask, required_mask):
    return observed_mask >= 0 and (observed_mask & required_mask) == required_mask


def match_sequence_ending(history, required_masks, end_index, max_gap):
    if end_index < 0 or end_index >= len(history):
        return False
    if not contains_required_tactics(history[end_index], required_masks[-1]):
        return False
    if len(required_masks) == 1:
        return True

    # Work backwards within the published gap allowance. An unavailable
    # observation interrupts sequence matching.
    for distance in range(1, max_gap + 2):
        previous_index = end_index - distance
        if previous_index < 0:
            break
        if history[previous_index] < 0:
            break
        if match_sequence_ending(
            history, required_masks[:-1], previous_index, max_gap
        ):
            return True
    return False


def sequence_opportunity_at(history, definition, end_index):
    if end_index < 0 or end_index >= len(history):
        return None
    if history[end_index] < 0:
        return None

    antecedent_masks = definition["antecedent_masks"]
    target_mask = definition["target_mask"]
    max_gap = definition["max_gap"]
    if match_sequence_ending(history, antecedent_masks, end_index, max_gap):
        return "Fresh"

    if definition["allow_pending"] and max_gap >= 1:
        previous_antecedent = match_sequence_ending(
            history, antecedent_masks, end_index - 1, max_gap
        )
        current_action = contains_required_tactics(history[end_index], target_mask)
        if previous_antecedent and not current_action:
            return "Pending"
    return None


def completed_sequence_at(history, definition, end_index, required_mask=None):
    if end_index <= 0 or end_index >= len(history):
        return False
    previous_opportunity = sequence_opportunity_at(history, definition, end_index - 1)
    if previous_opportunity is None:
        return False
    target_mask = definition["target_mask"] if required_mask is None else required_mask
    return contains_required_tactics(history[end_index], target_mask)


def recognize_sequences(state, definitions):
    history = state.history
    end_index = state.position - 1
    sequence_state = {}
    for candidate_id, definition in definitions.items():
        opportunity = sequence_opportunity_at(history, definition, end_index)
        completed = completed_sequence_at(history, definition, end_index)
        sequence_state[candidate_id] = {
            "fresh": opportunity == "Fresh",
            "pending": opportunity == "Pending",
            "eligible": opportunity is not None,
            "completed": completed,
        }
    return sequence_state

# ============================================================
# EXP-02.02B | Evaluate Recommendation Rules
# ============================================================

# Source: 3.4.2 / ENG-02.01 — Benchmark Deviation
def benchmark_reference_at(tactic, position, references):
    reference = references[tactic]
    if position in reference["observed"]:
        return reference["observed"][position], "Observed"
    if position > reference["last_observed_position"]:
        return reference["last_observed_mean"], "Extrapolated"
    return None, "Unavailable"


def evaluate_benchmark_rule(state, rule, references):
    conditions = rule["conditions"]
    tactic = conditions["tactic"]
    if state.position == 0:
        return None

    count = state.counts[tactic]
    density = count / state.position
    reference_mean, reference_status = benchmark_reference_at(
        tactic, state.position, references
    )
    if reference_mean is None:
        return None
    if reference_status not in conditions["reference_status_allowed"]:
        return None
    if conditions["requires_confirmed_absence"] and count != 0:
        return None
    if count < conditions["count_min"]:
        return None
    count_max = conditions["count_max"]
    if count_max is not None and count > count_max:
        return None
    if density >= reference_mean:
        return None

    return {
        "rule_id": rule["rule_id"],
        "recommendation_id": rule["recommendation_id"],
        "mechanism": rule["mechanism"],
        "tactic": tactic,
        "variant": rule["variant"],
        "position": state.position,
        "count": count,
        "density": density,
        "reference_mean": reference_mean,
        "reference_status": reference_status,
        "density_shortfall": reference_mean - density,
    }


def evaluate_benchmark_rules(state, rules, references):
    eligible_rules = {}
    for rule in rules:
        result = evaluate_benchmark_rule(state, rule, references)
        if result is not None:
            eligible_rules[rule["rule_id"]] = result
    return eligible_rules


# Source: 3.4.2 / ENG-02.02 — Reinforcement
def reinforcement_condition_satisfied(state, conditions):
    if state.position == 0:
        return False
    tactic = conditions["tactic"]
    count = state.counts[tactic]
    run_length = state.current_runs[tactic]
    last_occurrence = state.last_occurrences[tactic]

    if count < conditions["count_min"]:
        return False
    if "current_run_length_min" in conditions:
        if run_length < conditions["current_run_length_min"]:
            return False
    if "current_run_length" in conditions:
        if run_length != conditions["current_run_length"]:
            return False
    if "turns_since_last_occurrence_min" in conditions:
        if last_occurrence is None:
            return False
        if state.position - last_occurrence < conditions["turns_since_last_occurrence_min"]:
            return False
    return True


def evaluate_reinforcement_rule(state, rule):
    conditions = rule["conditions"]
    if not reinforcement_condition_satisfied(state, conditions):
        return None
    tactic = conditions["tactic"]
    last_occurrence = state.last_occurrences[tactic]
    turns_since_last = (
        state.position - last_occurrence if last_occurrence is not None else None
    )
    return {
        "rule_id": rule["rule_id"],
        "recommendation_id": rule["recommendation_id"],
        "mechanism": rule["mechanism"],
        "tactic": tactic,
        "variant": rule["variant"],
        "rule_label": rule["rule_label"],
        "position": state.position,
        "count": state.counts[tactic],
        "current_run_length": state.current_runs[tactic],
        "last_occurrence": last_occurrence,
        "turns_since_last_occurrence": turns_since_last,
        "conditions": conditions.copy(),
    }


def evaluate_reinforcement_rules(state, rules):
    eligible_rules = {}
    for rule in rules:
        result = evaluate_reinforcement_rule(state, rule)
        if result is not None:
            eligible_rules[rule["rule_id"]] = result
    return eligible_rules


# Source: 3.4.2 / ENG-02.03 — Sequential Opportunity
def evaluate_sequential_rule(state, rule, definitions, sequence_state=None):
    if state.position == 0:
        return None
    candidate_id = rule["candidate_id"]
    definition = definitions[candidate_id]

    if sequence_state is not None:
        signals = sequence_state[candidate_id]
        if signals["fresh"]:
            opportunity_status = "Fresh"
        elif signals["pending"]:
            opportunity_status = "Pending"
        else:
            opportunity_status = None
    else:
        opportunity_status = sequence_opportunity_at(
            state.history, definition, state.position - 1
        )
    if opportunity_status is None:
        return None

    target_tactics = decode_tactic_bitmask(definition["target_mask"], state.tactic_order)
    return {
        "rule_id": rule["rule_id"],
        "recommendation_id": rule["recommendation_id"],
        "mechanism": rule["mechanism"],
        "candidate_id": candidate_id,
        "pattern": definition["pattern"],
        "pattern_family": definition["pattern_family"],
        "opportunity_status": opportunity_status,
        "position": state.position,
        "antecedent_masks": definition["antecedent_masks"],
        "target_mask": definition["target_mask"],
        "target_tactics": target_tactics,
        "target_type": "Individual" if len(target_tactics) == 1 else "Combined",
        "max_gap": definition["max_gap"],
    }


def evaluate_sequential_rules(state, rules, definitions, sequence_state=None):
    eligible_rules = {}
    for rule in rules:
        result = evaluate_sequential_rule(
            state, rule, definitions, sequence_state=sequence_state
        )
        if result is not None:
            eligible_rules[rule["rule_id"]] = result
    return eligible_rules


# Source: 3.4.2 / ENG-02.04 — Diagnostic Patterns
# Some conditions depend on an opportunity that existed before this turn.
def capture_reinforcement_opportunities(state, definitions):
    return {
        rule_id: reinforcement_condition_satisfied(state, definition["conditions"])
        for rule_id, definition in definitions.items()
    }


def evaluate_diagnostic_condition(
    state, conditions, previous_reinforcement_opportunities, definitions
):
    if state.position == 0:
        return None
    current_tactics = set(state.current_tactics)
    current_required_tactic = conditions.get("current_turn_contains")
    if current_required_tactic is not None:
        if current_required_tactic not in current_tactics:
            return None

    if "cumulative_count" in conditions:
        tactic = current_required_tactic
        count = state.counts[tactic]
        if count != conditions["cumulative_count"]:
            return None
        return {
            "trigger_type": "First occurrence",
            "diagnostic_tactic": tactic,
            "cumulative_count": count,
            "current_run_length": state.current_runs[tactic],
            "position": state.position,
        }

    if "previous_opportunity_rule" in conditions:
        source_rule_id = conditions["previous_opportunity_rule"]
        if not previous_reinforcement_opportunities.get(source_rule_id, False):
            return None
        tactic = current_required_tactic
        return {
            "trigger_type": "Completed reinforcement",
            "diagnostic_tactic": tactic,
            "source_rule_id": source_rule_id,
            "cumulative_count": state.counts[tactic],
            "current_run_length": state.current_runs[tactic],
            "position": state.position,
        }

    if "match_any_completed_source_condition" in conditions:
        matched_sources = []
        for source_condition in conditions["match_any_completed_source_condition"]:
            candidate_id = source_condition["previous_candidate_id"]
            definition = definitions[candidate_id]
            required_tactics = source_condition["current_required_tactics"]
            required_mask = encode_tactics(required_tactics, state.tactic_order)
            completed = completed_sequence_at(
                state.history, definition, state.position - 1,
                required_mask=required_mask,
            )
            if completed:
                matched_sources.append({
                    "candidate_id": candidate_id,
                    "pattern": definition["pattern"],
                    "pattern_family": definition["pattern_family"],
                    "required_tactics": tuple(required_tactics),
                    "required_mask": required_mask,
                })
        if not matched_sources:
            return None
        return {
            "trigger_type": "Completed sequence",
            "matched_sources": matched_sources,
            "position": state.position,
        }

    if (
        "required_tactics_observed" in conditions
        or "omitted_tactics_not_yet_observed" in conditions
    ):
        required_tactics = conditions.get("required_tactics_observed", [])
        omitted_tactics = conditions.get("omitted_tactics_not_yet_observed", [])
        if not all(state.counts[t] > 0 for t in required_tactics):
            return None
        if not all(state.counts[t] == 0 for t in omitted_tactics):
            return None
        return {
            "trigger_type": "Presence and omission",
            "required_tactics_observed": tuple(required_tactics),
            "omitted_tactics_not_yet_observed": tuple(omitted_tactics),
            "required_tactic_counts": {t: state.counts[t] for t in required_tactics},
            "position": state.position,
        }

    raise ValueError(f"Unrecognized diagnostic condition: {conditions}")


def evaluate_diagnostic_rule(
    state, rule, previous_reinforcement_opportunities, definitions
):
    rationale = evaluate_diagnostic_condition(
        state, rule["conditions"], previous_reinforcement_opportunities, definitions
    )
    if rationale is None:
        return None
    return {
        "rule_id": rule["rule_id"],
        "recommendation_id": rule["recommendation_id"],
        "mechanism": rule["mechanism"],
        "diagnostic_family": rule["diagnostic_family"],
        "condition_label": rule["condition_label"],
        "rule_label": rule["rule_label"],
        "target_tactics": tuple(rule["target_tactics"]),
        "position": state.position,
        "rationale": rationale,
    }


def evaluate_diagnostic_rules(
    state, rules, previous_reinforcement_opportunities, definitions
):
    eligible_rules = {}
    for rule in rules:
        result = evaluate_diagnostic_rule(
            state, rule, previous_reinforcement_opportunities, definitions
        )
        if result is not None:
            eligible_rules[rule["rule_id"]] = result
    return eligible_rules


# Source: 3.4.2 / ENG-02.05 — Integrated eligibility
def evaluate_recommendation_eligibility(
    state, previous_reinforcement_opportunities, *,
    benchmark_rules, benchmark_lookup, reinforcement_rules,
    sequential_rules, sequence_definitions, diagnostic_rules
):
    if state.position == 0:
        return {}
    mechanism_results = (
        evaluate_benchmark_rules(state, benchmark_rules, benchmark_lookup),
        evaluate_reinforcement_rules(state, reinforcement_rules),
        evaluate_sequential_rules(state, sequential_rules, sequence_definitions),
        evaluate_diagnostic_rules(
            state, diagnostic_rules, previous_reinforcement_opportunities,
            sequence_definitions,
        ),
    )
    eligible_rules = {}
    for mechanism_result in mechanism_results:
        eligible_rules.update(mechanism_result)
    return eligible_rules


def summarize_eligible_rules(eligible_rules, ordered_primary_rule_ids):
    eligible_rule_ids = tuple(sorted(eligible_rules))
    eligible_recommendation_ids = tuple(sorted({
        result["recommendation_id"] for result in eligible_rules.values()
    }))
    primary_eligible_rule_ids = tuple(
        rule_id for rule_id in ordered_primary_rule_ids if rule_id in eligible_rules
    )
    primary_eligible_recommendation_ids = tuple(sorted({
        eligible_rules[rule_id]["recommendation_id"]
        for rule_id in primary_eligible_rule_ids
    }))
    extrapolated_benchmark_rule_ids = tuple(sorted(
        rule_id for rule_id, result in eligible_rules.items()
        if result["mechanism"] == "Benchmark Deviation"
        and result["reference_status"] == "Extrapolated"
    ))
    return {
        "eligible_rule_ids": eligible_rule_ids,
        "eligible_recommendation_ids": eligible_recommendation_ids,
        "primary_eligible_rule_ids": primary_eligible_rule_ids,
        "primary_eligible_recommendation_ids": primary_eligible_recommendation_ids,
        "extrapolated_benchmark_rule_ids": extrapolated_benchmark_rule_ids,
        "primary_candidate_available": bool(primary_eligible_rule_ids),
    }

# ============================================================
# EXP-02.02C | Select Recommendations and Record Exposure
# ============================================================

# Bind the function defaults to the frozen publication before defining them.
# Default defined in module header.
# Default defined in module header.


# Source: 3.4.2 / ENG-03.01
# Preserve both JSON encodings exactly. They are part of the seeded policy.
def derive_selection_episode_seed(identity, seed=PRIMARY_POLICY_SEED):
    payload = [int(seed), *[str(value) for value in identity]]
    digest = hashlib.sha256(json.dumps(payload).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def selection_hash(episode_seed, position, purpose, identifier=None):
    payload = [int(episode_seed), int(position), purpose, identifier]
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def selection_uniform_draw(episode_seed, position):
    value = selection_hash(episode_seed, position, "primary_sampling")
    return (value >> 11) / 2**53


def consolidate_recommendation_candidates(eligible_rules, rules_by_id, messages_by_id):
    grouped_rules = {}
    for rule_id, activation in eligible_rules.items():
        recommendation_id = rules_by_id[rule_id]["recommendation_id"]
        if activation["recommendation_id"] != recommendation_id:
            raise ValueError(f"Recommendation mapping mismatch: {rule_id}")
        grouped_rules.setdefault(recommendation_id, []).append(rule_id)

    def strongest_rules(rule_ids, score_field):
        if not rule_ids:
            return None, ()
        scores = {
            rule_id: float(rules_by_id[rule_id]["selection_priority"][score_field])
            for rule_id in rule_ids
        }
        best_score = max(scores.values())
        best_rule_ids = tuple(r for r in rule_ids if scores[r] == best_score)
        return best_score, best_rule_ids

    def representative_rule(rule_ids):
        if not rule_ids:
            return None
        return min(
            rule_ids,
            key=lambda rule_id: selection_hash(0, 0, "representative_rule", rule_id),
        )

    candidates = {}
    for recommendation_id, supporting_ids in grouped_rules.items():
        message = messages_by_id[recommendation_id]
        supporting_ids = tuple(sorted(supporting_ids))
        primary_ids = tuple(
            r for r in supporting_ids
            if rules_by_id[r]["selection_priority"]["primary_selection_eligible"]
        )
        alternative_ids = tuple(r for r in supporting_ids if r not in primary_ids)
        best_primary_score, best_primary_ids = strongest_rules(
            primary_ids, "conservative_score"
        )
        best_supporting_score, best_supporting_ids = strongest_rules(
            supporting_ids, "alternative_evidence_score"
        )
        primary_mechanisms = {rules_by_id[r]["mechanism"] for r in primary_ids}
        rule_details = {
            r: {
                "mechanism": rules_by_id[r]["mechanism"],
                "evidence_reference": rules_by_id[r]["evidence_reference"],
                "evidence_qualification": rules_by_id[r]["evidence_qualification"],
                "selection_priority": rules_by_id[r]["selection_priority"],
                "activation": eligible_rules[r],
            }
            for r in supporting_ids
        }
        candidates[recommendation_id] = {
            "recommendation_id": recommendation_id,
            "recommendation": message["recommendation"],
            "message_family": message["message_family"],
            "target_tactics": tuple(message["target_tactics"]),
            "target_variants": message["target_variants"],
            "message_definition": message,
            "supporting_rule_ids": supporting_ids,
            "primary_eligible_rule_ids": primary_ids,
            "alternative_rule_ids": alternative_ids,
            "primary_eligible": bool(primary_ids),
            "alternative_only": not bool(primary_ids),
            "best_supporting_rule_id": representative_rule(best_supporting_ids),
            "best_supporting_rule_ids": best_supporting_ids,
            "best_supporting_score": best_supporting_score,
            "best_primary_rule_id": representative_rule(best_primary_ids),
            "best_primary_rule_ids": best_primary_ids,
            "best_primary_score": best_primary_score,
            "primary_mechanism_count": len(primary_mechanisms),
            "rule_details": rule_details,
        }
    return candidates


def rank_primary_candidates(candidates, episode_seed, position):
    return sorted(
        (c for c in candidates.values() if c["primary_eligible"]),
        key=lambda c: (
            -c["best_primary_score"],
            -c["primary_mechanism_count"],
            selection_hash(episode_seed, position, "message_tie", c["recommendation_id"]),
        ),
    )


def select_primary_recommendation(
    candidates, episode_seed, position, pool_size=PRIMARY_POOL_SIZE
):
    ranked = rank_primary_candidates(candidates, episode_seed, position)
    if not ranked:
        return None
    if not isinstance(pool_size, int) or pool_size < 1:
        raise ValueError("Primary shortlist size must be a positive integer.")

    shortlist = ranked[:pool_size]
    scores = np.asarray([c["best_primary_score"] for c in shortlist], dtype=float)
    assert np.isfinite(scores).all() and (scores > 0).all()
    probabilities = scores / scores.sum()
    cumulative = probabilities.cumsum()
    cumulative[-1] = 1.0
    draw = selection_uniform_draw(episode_seed, position)
    selected_index = int(np.searchsorted(cumulative, draw, side="right"))
    selected = shortlist[selected_index]

    selected_rule_id = min(
        selected["best_primary_rule_ids"],
        key=lambda r: selection_hash(episode_seed, position, "supporting_rule_tie", r),
    )
    return {
        "rule_id": selected_rule_id,
        "recommendation_id": selected["recommendation_id"],
        "candidate": selected,
        "selected_evidence_score": float(scores[selected_index]),
        "best_eligible_score": float(scores[0]),
        "selected_primary_probability": float(probabilities[selected_index]),
        "primary_shortlist_size": len(shortlist),
        "primary_shortlist_ids": [c["recommendation_id"] for c in shortlist],
        "primary_shortlist_scores": scores.tolist(),
        "primary_shortlist_probabilities": probabilities.tolist(),
    }


# Source: 3.4.2 / ENG-03.02
# Supplementary messages must have distinct targets from the primary.
def recommendations_are_compatible(primary_candidate, other_candidate):
    if primary_candidate["recommendation_id"] == other_candidate["recommendation_id"]:
        return False
    return set(primary_candidate["target_tactics"]).isdisjoint(
        other_candidate["target_tactics"]
    )


def supplementary_rank_key(candidate, episode_seed, position):
    score = (
        candidate["best_primary_score"] if candidate["primary_eligible"]
        else candidate["best_supporting_score"]
    )
    return (
        -score,
        selection_hash(
            episode_seed, position, "supplementary_tie", candidate["recommendation_id"]
        ),
    )


def build_supplementary_pool(candidates, primary, config, episode_seed, position):
    if primary is None:
        return []
    compatible = [
        c for c in candidates.values()
        if recommendations_are_compatible(primary["candidate"], c)
    ]
    pool = []
    for primary_eligible, capacity, group in (
        (True, config["primary_pool_size"], "Primary-eligible"),
        (False, config["alternative_pool_size"], "Alternative-only"),
    ):
        ranked = sorted(
            [c for c in compatible if c["primary_eligible"] == primary_eligible],
            key=lambda c: supplementary_rank_key(c, episode_seed, position),
        )
        rule_field = "best_primary_rule_id" if primary_eligible else "best_supporting_rule_id"
        score_field = "best_primary_score" if primary_eligible else "best_supporting_score"
        pool.extend([
            {
                "candidate": c,
                "recommendation_id": c["recommendation_id"],
                "rule_id": c[rule_field],
                "pool_group": group,
                "evidence_score": c[score_field],
            }
            for c in ranked[:capacity]
        ])
    return pool


def recommendation_recency_weight(last_displayed_position, current_position, recency_strength):
    if current_position < 1:
        raise ValueError("Selection requires an observed user turn.")
    if not isfinite(recency_strength) or recency_strength < 0:
        raise ValueError("Recency strength must be finite and nonnegative.")
    if last_displayed_position is None:
        return 1.0 + recency_strength
    age = current_position - last_displayed_position
    if age < 1 or last_displayed_position < 1:
        raise ValueError("Display history must precede the current turn.")
    return 1.0 + recency_strength * (1.0 - 1.0 / age)


def weight_supplementary_pool(pool, last_displayed_positions, current_position, config):
    weighted_pool = []
    for entry in pool:
        last_position = last_displayed_positions.get(entry["recommendation_id"])
        weight = recommendation_recency_weight(
            last_position, current_position, config["recency_strength"]
        )
        weighted_pool.append({
            **entry,
            "last_displayed_position": last_position,
            "turns_since_display": (
                current_position - last_position if last_position is not None else None
            ),
            "sampling_weight": weight,
        })
    total_weight = sum(entry["sampling_weight"] for entry in weighted_pool)
    for entry in weighted_pool:
        entry["sampling_probability"] = entry["sampling_weight"] / total_weight
    return weighted_pool


def select_supplementary_recommendation(weighted_pool, rng):
    if not weighted_pool:
        return None
    if len(weighted_pool) == 1:
        selected = weighted_pool[0]
    else:
        selected = rng.choices(
            population=weighted_pool,
            weights=[entry["sampling_weight"] for entry in weighted_pool],
            k=1,
        )[0]
    return {
        "rule_id": selected["rule_id"],
        "recommendation_id": selected["recommendation_id"],
        "candidate": selected["candidate"],
        "pool_group": selected["pool_group"],
        "sampling_weight": selected["sampling_weight"],
        "sampling_probability": selected["sampling_probability"],
    }


def select_recommendation_pair(
    candidates, current_position, last_displayed_positions, rng, config, *, episode_seed
):
    for key in ("primary_pool_size", "alternative_pool_size"):
        if not isinstance(config[key], int) or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    primary = select_primary_recommendation(
        candidates, episode_seed, current_position,
        pool_size=config["primary_shortlist_size"],
    )
    pool = build_supplementary_pool(candidates, primary, config, episode_seed, current_position)
    weighted_pool = weight_supplementary_pool(
        pool, last_displayed_positions, current_position, config
    )
    supplementary = select_supplementary_recommendation(weighted_pool, rng)
    return {
        "primary": primary,
        "supplementary": supplementary,
        "supplementary_pool": weighted_pool,
    }


# Source: 3.4.2 / ENG-03.03
class RecommendationSelectionState:
    """Cache each decision and maintain the display history used for recency."""

    def __init__(self, config, seed=SEED):
        self.config = deepcopy(config)
        self.seed = seed
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.current_position = 0
        self.current_selection = None
        self.selected_history = {}
        self.displayed_history = {}
        self.last_displayed_positions = {}
        return self

    def select(self, candidates, position):
        if position < 1:
            raise ValueError("Task position must be positive.")
        if position < self.current_position:
            raise ValueError("Cannot select advice for an earlier turn.")
        if position == self.current_position:
            return self.current_selection

        result = select_recommendation_pair(
            candidates=candidates,
            current_position=position,
            last_displayed_positions=self.last_displayed_positions,
            rng=self.rng,
            config=self.config,
            episode_seed=self.seed,
        )
        self.current_position = position
        self.current_selection = result
        self.selected_history[position] = tuple(
            result[role]["recommendation_id"] for role in ("primary", "supplementary")
            if result[role] is not None
        )
        self.displayed_history[position] = ()
        return result

    def record_display(self, position, recommendation_ids):
        if position != self.current_position or self.current_selection is None:
            raise ValueError("Display must refer to the current decision point.")
        displayed_ids = set(recommendation_ids)
        selected_ids = set(self.selected_history[position])
        if not displayed_ids.issubset(selected_ids):
            raise ValueError("Cannot record a recommendation that was not selected.")

        all_displayed = set(self.displayed_history[position]) | displayed_ids
        self.displayed_history[position] = tuple(
            message_id for message_id in self.selected_history[position]
            if message_id in all_displayed
        )
        for message_id in displayed_ids:
            self.last_displayed_positions[message_id] = position
        return self.displayed_history[position]

# ============================================================
# EXP-02.02D | Assemble the Integrated Recommendation Engine
# ============================================================

# Source: 3.4.2 / ENG-04.01
class RecommendationEngine:
    """Process classified submissions using the published rules and selection policy."""

    def __init__(self, library, config, *, seed):
        self.library = deepcopy(library)
        self.config = deepcopy(config)
        self.seed = seed
        self.tactic_order = tuple(self.library["taxonomy"]["tactics"])
        self.unavailable_bitmask = self.library["taxonomy"]["unavailable_bitmask"]
        self.rules_by_id = {r["rule_id"]: r for r in self.library["rules"]}
        self.messages_by_id = {
            m["recommendation_id"]: m for m in self.library["recommendations"]
        }
        self.ordered_primary_rule_ids = tuple(self.library["primary_selection_rule_ids"])

        # Index position-specific benchmarks and compile the sequence
        # definitions used by both sequential and diagnostic rules.
        self.benchmark_lookup = {
            tactic: {
                "observed": {
                    record["position"]: record["reference_mean"]
                    for record in reference["observed_references"]
                },
                "last_observed_position": reference["last_observed_position"],
                "last_observed_mean": reference["last_observed_mean"],
            }
            for tactic, reference in self.library["benchmark_references"].items()
        }
        self.benchmark_rules = [
            r for r in self.library["rules"] if r["mechanism"] == "Benchmark Deviation"
        ]
        self.reinforcement_rules = [
            r for r in self.library["rules"] if r["mechanism"] == "Reinforcement"
        ]
        self.sequential_rules = [
            r for r in self.library["rules"] if r["mechanism"] == "Sequential Opportunity"
        ]
        self.diagnostic_rules = [
            r for r in self.library["rules"] if r["mechanism"] == "Diagnostic Patterns"
        ]
        self.reinforcement_supporting_conditions = (
            self.library["supporting_conditions"]["reinforcement"]
        )
        self.sequence_definitions = {
            r["candidate_id"]: compile_sequence_definition(r, self.tactic_order)
            for r in self.sequential_rules
        }
        for candidate_id, definition in self.library["supporting_conditions"]["sequential"].items():
            self.sequence_definitions[candidate_id] = compile_sequence_definition(
                definition, self.tactic_order
            )

        self.eligibility_inputs = {
            "benchmark_rules": self.benchmark_rules,
            "benchmark_lookup": self.benchmark_lookup,
            "reinforcement_rules": self.reinforcement_rules,
            "sequential_rules": self.sequential_rules,
            "sequence_definitions": self.sequence_definitions,
            "diagnostic_rules": self.diagnostic_rules,
        }
        self.state = ConversationalState(self.tactic_order)
        self.selection_state = RecommendationSelectionState(self.config, seed=self.seed)
        self.current_result = None
        self.pending_position = None

    def reset_task(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.state.reset()
        self.selection_state.reset(seed=self.seed)
        self.current_result = None
        self.pending_position = None
        return self

    def process_turn(
        self, tactic_bitmask, *, position,
        prediction_available=True, uncertain_no_steering=False
    ):
        position = index(position)
        if position < 1:
            raise ValueError("Task position must be positive.")

        observation_available = (
            bool(prediction_available)
            and tactic_bitmask is not None
            and tactic_bitmask != self.unavailable_bitmask
        )
        if self.pending_position is not None and position != self.pending_position:
            raise ValueError(
                f"Classification pending at Turn {self.pending_position}. "
                "Retry that turn or reset the task."
            )

        # A repeat request for an already processed observation returns its
        # saved decision. A different observation at that position is invalid.
        if position == self.state.position:
            if (
                not observation_available
                or index(tactic_bitmask) != self.state.current_bitmask
                or bool(uncertain_no_steering) != self.state.uncertain_no_steering
            ):
                raise ValueError("Observation differs from the processed turn.")
            return self.current_result

        expected_position = self.state.position + 1
        if position != expected_position:
            raise ValueError(f"Expected Turn {expected_position}, received Turn {position}.")

        if not observation_available:
            self.pending_position = position
            self.current_result = {
                "status": "classification_unavailable",
                "position": position,
                "guidance_for_position": None,
                "state": self.state.snapshot(),
                "eligible_rules": {},
                "eligibility_summary": summarize_eligible_rules({}, self.ordered_primary_rule_ids),
                "candidates": {},
                "selection": {"primary": None, "supplementary": None, "supplementary_pool": []},
            }
            return self.current_result

        tactic_bitmask = index(tactic_bitmask)
        decode_tactic_bitmask(tactic_bitmask, self.tactic_order)
        if uncertain_no_steering and tactic_bitmask != 0:
            raise ValueError("Uncertain No Steering requires a zero bitmask.")

        # Capture prior-turn opportunities before incorporating the new turn.
        previous_opportunities = capture_reinforcement_opportunities(
            self.state, self.reinforcement_supporting_conditions
        )
        self.state.advance(
            tactic_bitmask, position=position, uncertain_no_steering=uncertain_no_steering
        )
        eligible_rules = evaluate_recommendation_eligibility(
            self.state, previous_opportunities, **self.eligibility_inputs
        )
        eligibility_summary = summarize_eligible_rules(
            eligible_rules, self.ordered_primary_rule_ids
        )
        candidates = consolidate_recommendation_candidates(
            eligible_rules, self.rules_by_id, self.messages_by_id
        )
        selection = self.selection_state.select(candidates, position=position)
        self.current_result = {
            "status": "ready",
            "position": position,
            "guidance_for_position": position + 1,
            "state": self.state.snapshot(),
            "eligible_rules": eligible_rules,
            "eligibility_summary": eligibility_summary,
            "candidates": candidates,
            "selection": selection,
        }
        self.pending_position = None
        return self.current_result

    def record_display(self, position, recommendation_ids):
        if self.current_result is None or self.current_result["status"] != "ready":
            raise ValueError("No current recommendation decision is available.")
        return self.selection_state.record_display(
            position=position, recommendation_ids=recommendation_ids
        )


# Source: 3.4.2 / ENG-05.05
class OpeningRecommendationEngine(RecommendationEngine):
    """Extend the submitted-turn engine with the published Turn 0 policy."""

    def __init__(self, library, config, *, seed):
        super().__init__(library, config, seed=seed)
        policy = self.library["opening_recommendations"]

        # Both the ordering and the full-precision weights are needed
        # to reproduce the opening selected for an episode.
        self.opening_ids = [entry["message_id"] for entry in policy]
        self.opening_weights = [entry["selection_probability"] for entry in policy]
        self.opening_by_id = {entry["message_id"]: entry for entry in policy}
        if not policy or len(self.opening_by_id) != len(policy):
            raise ValueError("Opening message IDs must be nonempty and unique.")
        if not all(isfinite(weight) and weight > 0 for weight in self.opening_weights):
            raise ValueError("Opening probabilities must be finite and positive.")
        if not np.isclose(sum(self.opening_weights), 1.0):
            raise ValueError("Opening probabilities must sum to one.")
        self.opening_result = None

    def reset_task(self, seed=None):
        super().reset_task(seed=seed)
        self.opening_result = None
        return self

    def get_opening_guidance(self):
        if self.state.position != 0 or self.pending_position is not None:
            raise ValueError("Opening guidance is available only before the first submission.")

        # The opening draw has its own seed. Refreshing the opening leaves
        # the submitted-turn random stream untouched.
        if self.opening_result is None:
            opening_seed = selection_hash(self.seed, 0, "opening_recommendation")
            opening_rng = random.Random(opening_seed)
            selected_id = opening_rng.choices(
                self.opening_ids, weights=self.opening_weights, k=1
            )[0]
            entry = self.opening_by_id[selected_id]
            self.opening_result = {
                "position": 0,
                "guidance_for_position": 1,
                "recommendation_id": selected_id,
                "message": entry["message"],
                "pattern": entry["pattern"],
                "selection_probability": entry["selection_probability"],
            }
        return self.opening_result.copy()

    def record_opening_display(self):
        if self.state.position != 0 or self.pending_position is not None:
            raise ValueError("The opening screen is no longer active.")
        if self.opening_result is None:
            raise ValueError("Select opening guidance before recording a display.")

        selected_id = self.opening_result["recommendation_id"]
        displayed_ids = (selected_id,)
        history = self.selection_state
        history.selected_history[0] = displayed_ids
        history.displayed_history[0] = displayed_ids
        history.last_displayed_positions[selected_id] = 0
        return displayed_ids


# ============================================================
# VERIFIED RUNTIME ASSETS
# ============================================================

def load_verified_assets(
    artifact_dir=DEFAULT_ARTIFACT_DIR,
    *,
    include_qa=False,
):
    """
    Verify publication identity, checksums and frozen policy.

    Runtime loading requires only the operational library,
    configuration and manifest. QA files are development-only.
    """

    root = Path(artifact_dir)

    manifest = json.loads(
        (root / "recommendation_engine_manifest.json")
        .read_text(encoding="utf-8")
    )

    if (
        manifest["engine_version"] != ENGINE_VERSION
        or manifest["operational_schema_version"]
            != OPERATIONAL_SCHEMA_VERSION
        or manifest["validation"]["integrated_engine_passed"]
            is not True
    ):

        raise ValueError(
            "Incompatible recommendation publication"
        )

    assets = manifest["artifacts"]

    required = {
        "operational_library",
        "engine_configuration",
    }

    if include_qa:

        required |= {
            "opening_qa_reference",
            "qa_reference",
            "development_handoff",
        }

    paths = {}

    # Verify the published SHA-256 fingerprint of every
    # required artifact before using its contents.

    for name in sorted(required):

        item = assets[name]

        path = root / item["filename"]

        if hashlib.sha256(
            path.read_bytes()
        ).hexdigest() != item["sha256"]:

            raise ValueError(
                f"Checksum mismatch: {path.name}"
            )

        paths[name] = path

    library = json.loads(
        paths["operational_library"]
        .read_text(encoding="utf-8")
    )

    config = json.loads(
        paths["engine_configuration"]
        .read_text(encoding="utf-8")
    )

    taxonomy = library["taxonomy"]

    order = (
        "GOAL", "CTX", "REQ", "CLA",
        "REV", "APX", "VER", "CTM",
    )

    policy = library["selection_policy"]

    # Prevent incompatible taxonomy versions, bit encodings
    # or selection parameters from changing the frozen policy.

    if (
        library["engine_version"] != ENGINE_VERSION
        or library["schema_version"]
            != OPERATIONAL_SCHEMA_VERSION
        or taxonomy["operational_taxonomy_version"] != "1.2.0"
        or taxonomy["recommendation_design_taxonomy_version"]
            != "1.3"
        or tuple(taxonomy["tactics"]) != order
        or taxonomy["tactic_bits"] != {
            t: 1 << i for i, t in enumerate(order)
        }
        or taxonomy["unavailable_bitmask"] != -1
        or taxonomy["no_steering_bitmask"] != 0
        or policy["primary_pool_size"] != PRIMARY_POOL_SIZE
        or policy["sampling_seed"] != PRIMARY_POLICY_SEED
        or config != {
            "primary_shortlist_size": 3,
            "primary_pool_size": 3,
            "alternative_pool_size": 2,
            "recency_strength": 1.0,
        }
        or len(library["rules"]) != 90
        or len(library["recommendations"]) != 41
        or len(library["opening_recommendations"]) != 10
    ):

        raise ValueError(
            "Unexpected frozen selection contract"
        )

    return library, config, manifest, paths


def load_engine(
    *,
    seed,
    artifact_dir=DEFAULT_ARTIFACT_DIR,
):
    """
    Create an independent task-specific recommendation engine.

    Stateful engine instances must not be shared across
    unrelated tasks or browser sessions.
    """

    library, config, _, _ = load_verified_assets(
        artifact_dir
    )

    return OpeningRecommendationEngine(
        library,
        config,
        seed=seed,
    )

