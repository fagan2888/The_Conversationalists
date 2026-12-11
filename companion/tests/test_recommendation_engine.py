"""Historical recommendation regression.

HIGH-LEVEL OVERVIEW
-------------------
Replay 100 openings and 805 submitted turns using the
original EXP-02.04 comparison logic.

No historical dialogue or hosted LLM requests are needed.
The historical explorer UI is excluded from this test.
"""

import unittest

from copy import deepcopy

import numpy as np
import pandas as pd

from companion.src.recommendation_engine import (
    OpeningRecommendationEngine,
    derive_selection_episode_seed,
    load_verified_assets,
)

TAXONOMY_VERSION = "1.2.0"

TACTIC_ORDER = (
    "GOAL", "CTX", "REQ", "CLA",
    "REV", "APX", "VER", "CTM",
)

TACTIC_BITS = {
    t: 1 << i
    for i, t in enumerate(TACTIC_ORDER)
}

EPISODE_KEYS = [
    "HF_conversation_id",
    "episode_id",
    "cohort",
    "phase3_split",
]


# ============================================================
# EXP-02.04 | Verify Replay Against the Published Engine References
# ============================================================

# These helpers project a live decision into the fields published by
# 3.4.2. The expected values come from the two frozen Parquet files.
def primary_qa_values(primary):
    fields = [
        "selected_evidence_score", "best_eligible_score",
        "selected_primary_probability", "primary_shortlist_size",
        "primary_shortlist_ids", "primary_shortlist_scores",
        "primary_shortlist_probabilities",
    ]
    if primary is None:
        return {
            "selected_rule_id": None,
            "selected_recommendation_id": None,
            "primary_candidate_available": False,
            "selected_evidence_score": np.nan,
            "best_eligible_score": np.nan,
            "selected_primary_probability": np.nan,
            "primary_shortlist_size": 0,
            "primary_shortlist_ids": [],
            "primary_shortlist_scores": [],
            "primary_shortlist_probabilities": [],
        }
    return {
        "selected_rule_id": primary["rule_id"],
        "selected_recommendation_id": primary["recommendation_id"],
        "primary_candidate_available": True,
        **{field: primary[field] for field in fields},
    }


def selected_message_ids(selection):
    return tuple(
        selection[role]["recommendation_id"]
        for role in ("primary", "supplementary")
        if selection[role] is not None
    )


def qa_publication_value(value):
    if isinstance(value, (tuple, list, np.ndarray)):
        return [qa_publication_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or pd.isna(value):
        return None
    return value


def build_engine_qa_record(turn, episode_seed, result, displayed_ids):
    selection = result["selection"]
    primary = selection["primary"]
    supplementary = selection["supplementary"]
    pool = selection["supplementary_pool"]

    record = {key: str(getattr(turn, key)) for key in EPISODE_KEYS}
    record.update({
        "position": int(turn.position),
        "episode_seed": str(episode_seed),
        "tactic_bitmask": int(turn.tactic_bitmask),
        "prediction_available": bool(turn.prediction_available),
        "low_confidence": bool(turn.low_confidence),
        "uncertain_no_steering": bool(turn.low_confidence and int(turn.tactic_bitmask) == 0),
        "expected_status": result["status"],
        "expected_guidance_for_position": result["guidance_for_position"],
    })
    for fields in (result["eligibility_summary"], primary_qa_values(primary)):
        for field, value in fields.items():
            record[f"expected_{field}"] = qa_publication_value(value)

    supplementary_fields = {
        "expected_supplementary_rule_id": "rule_id",
        "expected_supplementary_recommendation_id": "recommendation_id",
        "expected_supplementary_pool_group": "pool_group",
        "expected_supplementary_probability": "sampling_probability",
    }
    for output_field, source_field in supplementary_fields.items():
        record[output_field] = (
            qa_publication_value(supplementary[source_field])
            if supplementary is not None else None
        )

    pool_fields = {
        "expected_supplementary_pool_rule_ids": "rule_id",
        "expected_supplementary_pool_message_ids": "recommendation_id",
        "expected_supplementary_pool_groups": "pool_group",
        "expected_supplementary_last_displayed_positions": "last_displayed_position",
        "expected_supplementary_sampling_weights": "sampling_weight",
        "expected_supplementary_sampling_probabilities": "sampling_probability",
    }
    for output_field, source_field in pool_fields.items():
        record[output_field] = [
            qa_publication_value(entry[source_field]) for entry in pool
        ]
    record["expected_selected_recommendation_ids"] = list(selected_message_ids(selection))
    record["expected_displayed_recommendation_ids"] = list(displayed_ids)
    return record


def validate_published_replay():
    # Verify both taxonomy identities, the bit encoding, and the inventory
    # before comparing decisions. All policy values come from the publication.
    taxonomy = operational_library["taxonomy"]
    assert taxonomy["operational_taxonomy_version"] == TAXONOMY_VERSION == "1.2.0"
    assert taxonomy["recommendation_design_taxonomy_version"] == "1.3"
    assert tuple(taxonomy["tactics"]) == TACTIC_ORDER
    assert taxonomy["tactic_bits"] == TACTIC_BITS
    assert len(operational_library["rules"]) == 90
    assert len(operational_library["recommendations"]) == 41
    assert len(operational_library["opening_recommendations"]) == 10

    contract = engine_manifest["validation"]
    keys = contract["qa_episode_keys"]
    assert list(EPISODE_KEYS) == keys
    assert contract["numerical_absolute_tolerance"] == 1e-12
    assert contract["numerical_relative_tolerance"] == 0

    opening_rows = pd.read_parquet(engine_asset_paths["opening_qa_reference"])
    turns = pd.read_parquet(engine_asset_paths["qa_reference"])
    for table, schema in (
        (opening_rows, "opening_qa_fields"),
        (turns, "qa_reference_fields"),
    ):
        assert list(table.columns) == [field["name"] for field in contract[schema]]
        assert not table.duplicated(keys + ["position"]).any()

    assert len(opening_rows) == contract["opening_qa_rows"] == 100
    assert len(turns) == contract["qa_reference_rows"] == 805
    assert opening_rows.groupby("phase3_split").size().to_dict() == {"dev": 50, "train": 50}
    assert not opening_rows.duplicated(keys).any()
    groups = turns.groupby(keys, sort=False)
    assert set(groups.indices) == set(opening_rows[keys].itertuples(index=False, name=None))

    def equal(actual, expected):
        # Parquet may return lists as arrays and nulls as NaN. Normalize
        # these representations while preserving list order and null positions.
        actual = qa_publication_value(actual)
        expected = qa_publication_value(expected)
        if isinstance(expected, list):
            return (
                isinstance(actual, list)
                and len(actual) == len(expected)
                and all(equal(a, e) for a, e in zip(actual, expected))
            )
        if actual is None or expected is None:
            return actual is expected
        if isinstance(expected, float):
            return np.isclose(actual, expected, atol=1e-12, rtol=0)
        return actual == expected

    def compare(record, expected, key):
        assert set(record) == set(expected), f"QA fields differ at {key}"
        for field in expected:
            assert equal(record[field], expected[field]), (
                f"{key}, {field}: got {record[field]!r}, expected {expected[field]!r}"
            )

    policy = operational_library["selection_policy"]
    messages = {
        entry["message_id"]: entry for entry in operational_library["opening_recommendations"]
    }

    for expected in opening_rows.to_dict("records"):
        identity = tuple(expected[key] for key in keys)
        seed = derive_selection_episode_seed(identity, seed=policy["sampling_seed"])
        engine = OpeningRecommendationEngine(operational_library, engine_config, seed=seed)

        # Check the opening before and after recording its display.
        opening = engine.get_opening_guidance()
        assert engine.get_opening_guidance() == opening
        assert not engine.selection_state.displayed_history
        opening_id = opening["recommendation_id"]
        entry = messages[opening_id]
        assert opening["message"] == entry["message"]
        assert opening["pattern"] == entry["pattern"]
        shown = engine.record_opening_display()
        assert engine.record_opening_display() == shown == (opening_id,)
        assert engine.selection_state.displayed_history == {0: shown}

        compare({
            **dict(zip(keys, identity)),
            "episode_seed": str(seed),
            "position": opening["position"],
            "guidance_for_position": opening["guidance_for_position"],
            "expected_opening_id": opening_id,
            "expected_target_mask": entry["target_mask"],
            "expected_selection_probability": opening["selection_probability"],
            "expected_displayed_id": shown[0],
        }, expected, (identity, 0))

        # Compare every published field at every submitted position.
        observations = groups.get_group(identity).sort_values("position")
        for turn in observations.itertuples(index=False):
            args = {
                "position": turn.position,
                "prediction_available": turn.prediction_available,
                "uncertain_no_steering": turn.uncertain_no_steering,
            }
            result = engine.process_turn(turn.tactic_bitmask, **args)
            assert engine.process_turn(turn.tactic_bitmask, **args) is result
            assert engine.selection_state.displayed_history[turn.position] == ()

            selected = selected_message_ids(result["selection"])
            displayed = engine.record_display(turn.position, selected)
            assert engine.record_display(turn.position, selected) == displayed
            actual = build_engine_qa_record(turn, seed, result, displayed)
            compare(actual, turn._asdict(), (identity, turn.position))

        # Reusing an engine for a fresh task clears its previous exposure
        # history and reproduces the opening when given the same seed.
        engine.reset_task(seed=seed)
        assert engine.state.position == 0 and engine.pending_position is None
        assert not engine.selection_state.selected_history
        assert not engine.selection_state.displayed_history
        assert not engine.selection_state.last_displayed_positions
        assert engine.get_opening_guidance() == opening

    # Exercise classification states that ordinary classified replay rows
    # do not cover: unavailable, retry at the same position, and uncertain zero.
    pending = engine.process_turn(None, position=1, prediction_available=False)
    assert pending["status"] == "classification_unavailable"
    assert engine.state.position == 0

    for opening_method in (engine.get_opening_guidance, engine.record_opening_display):
        try:
            opening_method()
        except ValueError:
            pass
        else:
            raise AssertionError("Turn 0 remained available while classification was pending.")

    recovered = engine.process_turn(0, position=1, uncertain_no_steering=True)
    assert recovered["status"] == "ready" and engine.state.uncertain_no_steering
    assert engine.pending_position is None
    engine.reset_task(seed=seed)
    assert engine.state.position == 0 and not engine.state.uncertain_no_steering

    print(
        f"Frozen-reference parity passed for "
        f"{len(opening_rows)} openings and "
        f"{len(turns)} submitted turns."
    )




class RecommendationEngineRegressionTests(unittest.TestCase):

    def test_frozen_reference_parity(self):
        """
        Run the original published decision comparisons.
        """

        self.assertTrue(
            __debug__,
            "Run without Python -O",
        )

        global operational_library
        global engine_config
        global engine_manifest
        global engine_asset_paths

        (
            operational_library,
            engine_config,
            engine_manifest,
            engine_asset_paths,
        ) = load_verified_assets(
            include_qa=True
        )

        validate_published_replay()
