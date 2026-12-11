"""
Regression tests for steering-guided prompt augmentation.

Validate instruction coverage, recommendation composition,
chronological alignment, presentation boundaries and provenance.

All tests are local. The published-library coverage test loads
verified recommendation assets but does not initialize fitted
classifiers or execute hosted LLM requests.
"""

import json
import unittest

from copy import deepcopy

from companion.src.prompt_augmentation import (
    ADVISORY_MODE,
    AUGMENTED_MODE,
    TACTIC_INSTRUCTIONS,
    COMBINATION_INSTRUCTIONS,
    normalize_tactics,
    assemble_instruction,
    assemble_grouped_instruction,
    resolve_instruction_groups,
    build_augmentation_snapshot,
    extract_target_tactics,
)


# ============================================================
# 1. CONTROLLED RECOMMENDATION FIXTURES
# ============================================================

def adaptive_record():
    """Construct primary and supplementary recommendation records."""
    return {
        "engine_version": "2.1.0",
        "task_id": "test-task",
        "position": 3,
        "guidance_for_position": 4,
        "status": "ready",
        "selected_ids": ["PRIMARY-CLA", "SUPPLEMENTARY-APX"],
        "displayed_ids": ["PRIMARY-CLA", "SUPPLEMENTARY-APX"],
        "messages": [
            {
                "role": "primary",
                "recommendation_id": "PRIMARY-CLA",
                "message": "Request further explanation.",
                "target_tactics": ["CLA"],
            },
            {
                "role": "supplementary",
                "recommendation_id": "SUPPLEMENTARY-APX",
                "message": "Explore alternatives and their details.",
                "target_tactics": ["APX", "CLA"],
            },
        ],
    }


def opening_record():
    """Construct opening guidance with a three-tactic pattern."""
    return {
        "engine_version": "2.1.0",
        "task_id": "test-task",
        "position": 0,
        "guidance_for_position": 1,
        "status": "ready",
        "selected_ids": ["OPEN-GOAL-CTX-REQ"],
        "displayed_ids": ["OPEN-GOAL-CTX-REQ"],
        "messages": [
            {
                "role": "opening",
                "recommendation_id": "OPEN-GOAL-CTX-REQ",
                "message": "Describe your goal, context and requirements.",
                "pattern": "GOAL + CTX + REQ",
            },
        ],
    }


def prepare(
    record,
    *,
    mode=AUGMENTED_MODE,
    task_id="test-task",
    task_position=4,
    visible_ids=("PRIMARY-CLA", "SUPPLEMENTARY-APX"),
):
    """Invoke the production snapshot builder with controlled inputs."""
    return build_augmentation_snapshot(
        record,
        mode=mode,
        task_id=task_id,
        task_position=task_position,
        visible_ids=visible_ids,
    )


# ============================================================
# 2. INSTRUCTION LIBRARY TESTS
# ============================================================

class TestInstructionLibrary(unittest.TestCase):
    def test_common_response_contract_is_preserved(self):
        from companion.src.prompt_augmentation import COMMON_INSTRUCTION

        required_phrases = (
            "first line MUST declare",
            "Steering suggestion:",
            "Steering suppressed:",
            "already_satisfied",
            "irrelevant",
            "user_declined",
            "unsafe_or_urgent",
            "In your next prompt,",
            "Never recommend external activities",
            "After the decision line, add a blank line",
        )

        for phrase in required_phrases:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, COMMON_INSTRUCTION)

    def test_complete_tactic_coverage(self):
        """All eight tactics have conditional instructions."""
        self.assertEqual(
            set(TACTIC_INSTRUCTIONS),
            {"GOAL", "CTX", "REQ", "CLA", "REV", "APX", "VER", "CTM"},
        )

        for instruction in TACTIC_INSTRUCTIONS.values():
            self.assertTrue(instruction.startswith("If "))

    def test_complete_combination_coverage(self):
        """All 14 approved multi-tactic combinations are defined."""
        expected = {
            ("GOAL", "CTX"),
            ("GOAL", "REQ"),
            ("GOAL", "CTM"),
            ("CTX", "REQ"),
            ("CTX", "CLA"),
            ("CTX", "APX"),
            ("CTX", "CTM"),
            ("REQ", "CLA"),
            ("REQ", "APX"),
            ("REQ", "CTM"),
            ("CLA", "APX"),
            ("GOAL", "CTX", "REQ"),
            ("GOAL", "REQ", "CTM"),
            ("CTX", "REQ", "CTM"),
        }

        self.assertEqual(
            set(COMBINATION_INSTRUCTIONS),
            expected,
        )

        self.assertEqual(
            len(TACTIC_INSTRUCTIONS)
            + len(COMBINATION_INSTRUCTIONS),
            22,
        )

        for instruction in COMBINATION_INSTRUCTIONS.values():
            self.assertTrue(instruction.startswith("If "))

    def test_opening_pattern_extraction(self):
        """Opening patterns resolve to their constituent tactics."""
        message = opening_record()["messages"][0]

        self.assertEqual(
            extract_target_tactics(message),
            ["GOAL", "CTX", "REQ"],
        )

    def test_instruction_deduplication(self):
        """Duplicate standalone tactics produce one instruction."""
        instruction = assemble_instruction(
            ["CLA", "APX", "CLA"]
        )

        self.assertEqual(
            instruction.count(TACTIC_INSTRUCTIONS["CLA"]),
            1,
        )

        self.assertEqual(
            instruction.count(TACTIC_INSTRUCTIONS["APX"]),
            1,
        )

        self.assertLess(
            instruction.index(TACTIC_INSTRUCTIONS["CLA"]),
            instruction.index(TACTIC_INSTRUCTIONS["APX"]),
        )

    def test_empty_instruction(self):
        """No tactics produce no augmentation."""
        self.assertEqual(assemble_instruction([]), "")
        self.assertEqual(assemble_grouped_instruction([]), "")

    def test_unknown_tactic_rejected(self):
        """Unknown tactic codes cannot become instructions."""
        with self.assertRaises(ValueError):
            assemble_instruction(["UNKNOWN"])


# ============================================================
# 3. COMBINATION-AWARE ASSEMBLY TESTS
# ============================================================

class TestCombinationAssembly(unittest.TestCase):

    def test_combination_order_independence(self):
        """REQ+CTX and CTX+REQ resolve to the same template."""
        first = assemble_grouped_instruction([
            ["REQ", "CTX"]
        ])

        second = assemble_grouped_instruction([
            ["CTX", "REQ"]
        ])

        self.assertEqual(first, second)

        self.assertIn(
            COMBINATION_INSTRUCTIONS[("CTX", "REQ")],
            first,
        )

    def test_combined_template_used(self):
        """An approved combination uses one integrated instruction."""
        instruction = assemble_grouped_instruction([
            ["CTX", "REQ"]
        ])

        self.assertIn(
            COMBINATION_INSTRUCTIONS[("CTX", "REQ")],
            instruction,
        )

        self.assertNotIn(
            TACTIC_INSTRUCTIONS["CTX"],
            instruction,
        )

        self.assertNotIn(
            TACTIC_INSTRUCTIONS["REQ"],
            instruction,
        )

    def test_independent_recommendations_preserved(self):
        """Separate recommendations do not create a new combination."""
        groups = resolve_instruction_groups([
            ["CTX"],
            ["REQ"],
        ])

        self.assertEqual(
            groups,
            [("CTX",), ("REQ",)],
        )

    def test_single_and_combined_recommendations(self):
        """Independent primary and combined supplementary guidance survive."""
        groups = resolve_instruction_groups([
            ["CLA"],
            ["CTX", "REQ"],
        ])

        self.assertEqual(
            groups,
            [("CLA",), ("CTX", "REQ")],
        )

    def test_redundant_subset_removed(self):
        """A combined instruction subsumes its standalone constituent."""
        groups = resolve_instruction_groups([
            ["CLA"],
            ["CLA", "APX"],
        ])

        self.assertEqual(
            groups,
            [("CLA", "APX")],
        )

    def test_partially_overlapping_combinations(self):
        """Distinct overlapping combinations are preserved."""
        groups = resolve_instruction_groups([
            ["GOAL", "CTX"],
            ["CTX", "REQ"],
        ])

        self.assertEqual(
            groups,
            [("GOAL", "CTX"), ("CTX", "REQ")],
        )

    def test_duplicate_combinations_removed(self):
        """Repeated combination identities are rendered once."""
        groups = resolve_instruction_groups([
            ["CTX", "REQ"],
            ["REQ", "CTX"],
        ])

        self.assertEqual(
            groups,
            [("CTX", "REQ")],
        )

    def test_unseen_combination_fallback(self):
        """Unknown compositions fall back to trusted individual templates."""
        groups = resolve_instruction_groups([
            ["VER", "REV"]
        ])

        self.assertEqual(
            groups,
            [("REV",), ("VER",)],
        )

        instruction = assemble_grouped_instruction([
            ["VER", "REV"]
        ])

        self.assertIn(
            TACTIC_INSTRUCTIONS["REV"],
            instruction,
        )

        self.assertIn(
            TACTIC_INSTRUCTIONS["VER"],
            instruction,
        )


# ============================================================
# 4. AUGMENTATION SNAPSHOT TESTS
# ============================================================

class TestAugmentationSnapshot(unittest.TestCase):

    def test_advisory_mode(self):
        """Advisory mode never produces augmentation."""
        snapshot = prepare(
            adaptive_record(),
            mode=ADVISORY_MODE,
        )

        self.assertEqual(snapshot["status"], "disabled")
        self.assertEqual(snapshot["instruction"], "")
        self.assertEqual(snapshot["recommendation_ids"], [])
        self.assertEqual(snapshot["instruction_groups"], [])

    def test_both_presented_recommendations(self):
        """Retain both identities while eliminating redundant instructions."""
        snapshot = prepare(adaptive_record())

        self.assertEqual(snapshot["status"], "prepared")
        self.assertEqual(snapshot["source_position"], 3)
        self.assertEqual(snapshot["task_position"], 4)

        self.assertEqual(
            snapshot["recommendation_ids"],
            ["PRIMARY-CLA", "SUPPLEMENTARY-APX"],
        )

        self.assertEqual(
            snapshot["target_tactics"],
            ["CLA", "APX"],
        )

        self.assertEqual(
            len(snapshot["recommendation_groups"]),
            2,
        )

        self.assertEqual(
            snapshot["instruction_groups"],
            [["CLA", "APX"]],
        )

        self.assertIn(
            COMBINATION_INSTRUCTIONS[("CLA", "APX")],
            snapshot["instruction"],
        )

        self.assertNotIn(
            TACTIC_INSTRUCTIONS["CLA"],
            snapshot["instruction"],
        )

    def test_current_visibility_overrides_exposure_history(self):
        """Previously viewed supplementary guidance may now be hidden."""
        snapshot = prepare(
            adaptive_record(),
            visible_ids=("PRIMARY-CLA",),
        )

        self.assertEqual(snapshot["status"], "prepared")
        self.assertEqual(snapshot["target_tactics"], ["CLA"])
        self.assertEqual(snapshot["instruction_groups"], [["CLA"]])

        self.assertNotIn(
            COMBINATION_INSTRUCTIONS[("CLA", "APX")],
            snapshot["instruction"],
        )

    def test_no_visible_guidance(self):
        """Prior exposure alone cannot authorize augmentation."""
        snapshot = prepare(
            adaptive_record(),
            visible_ids=(),
        )

        self.assertEqual(snapshot["status"], "no_visible_guidance")
        self.assertEqual(snapshot["instruction"], "")

    def test_opening_augmentation(self):
        """A three-tactic opening uses its dedicated template."""
        snapshot = prepare(
            opening_record(),
            task_position=1,
            visible_ids=("OPEN-GOAL-CTX-REQ",),
        )

        self.assertEqual(snapshot["status"], "prepared")
        self.assertEqual(snapshot["source_position"], 0)

        self.assertEqual(
            snapshot["target_tactics"],
            ["GOAL", "CTX", "REQ"],
        )

        self.assertEqual(
            snapshot["instruction_groups"],
            [["GOAL", "CTX", "REQ"]],
        )

        self.assertIn(
            COMBINATION_INSTRUCTIONS[("GOAL", "CTX", "REQ")],
            snapshot["instruction"],
        )

    def test_stale_task_rejected(self):
        """Recommendations cannot cross analytical task boundaries."""
        snapshot = prepare(
            adaptive_record(),
            task_id="another-task",
        )

        self.assertEqual(snapshot["status"], "stale_guidance")
        self.assertEqual(snapshot["instruction"], "")

    def test_stale_position_rejected(self):
        """Recommendations cannot be reused for later turns."""
        snapshot = prepare(
            adaptive_record(),
            task_position=5,
        )

        self.assertEqual(snapshot["status"], "stale_guidance")
        self.assertEqual(snapshot["instruction"], "")

    def test_unavailable_guidance(self):
        """Missing or blocked decisions remain nonfatal."""
        snapshot = prepare(None)

        self.assertEqual(snapshot["status"], "no_guidance")
        self.assertEqual(snapshot["instruction"], "")

        record = adaptive_record()
        record["status"] = "blocked_by_missing_history"

        snapshot = prepare(record)

        self.assertEqual(snapshot["status"], "guidance_unavailable")
        self.assertEqual(snapshot["instruction"], "")

    def test_undisplayed_recommendation_rejected(self):
        """Selected but undisplayed guidance cannot be applied."""
        record = adaptive_record()
        record["displayed_ids"] = ["PRIMARY-CLA"]

        snapshot = prepare(record)

        self.assertEqual(snapshot["status"], "invalid_guidance")
        self.assertEqual(snapshot["instruction"], "")

    def test_malformed_tactics_fail_safely(self):
        """Invalid recommendation metadata cannot interrupt chat."""
        record = adaptive_record()
        record["messages"][0]["target_tactics"] = ["UNKNOWN"]

        snapshot = prepare(record)

        self.assertEqual(snapshot["status"], "invalid_guidance")
        self.assertEqual(snapshot["instruction"], "")

    def test_snapshot_independence(self):
        """Record changes cannot alter prepared instructions."""
        record = adaptive_record()
        original = deepcopy(record)

        snapshot = prepare(record)
        captured = deepcopy(snapshot)

        self.assertEqual(record, original)

        record["messages"][0]["target_tactics"].append("VER")
        record["displayed_ids"].clear()

        self.assertEqual(snapshot, captured)

    def test_json_serialization(self):
        """Augmentation records support strict JSON serialization."""
        snapshot = prepare(adaptive_record())

        restored = json.loads(
            json.dumps(snapshot, allow_nan=False)
        )

        self.assertEqual(snapshot, restored)

    def test_only_trusted_instruction_templates(self):
        """Recommendation wording cannot become model instructions."""
        record = adaptive_record()

        record["messages"][0]["message"] = (
            "UNTRUSTED_RECOMMENDATION_TEXT_SENTINEL"
        )

        snapshot = prepare(record)

        self.assertEqual(snapshot["status"], "prepared")

        self.assertNotIn(
            "UNTRUSTED_RECOMMENDATION_TEXT_SENTINEL",
            snapshot["instruction"],
        )

    def test_unsupported_mode(self):
        """Unimplemented modes cannot activate augmentation."""
        snapshot = prepare(
            adaptive_record(),
            mode="intelligent",
        )

        self.assertEqual(snapshot["status"], "unsupported_mode")
        self.assertEqual(snapshot["instruction"], "")


# ============================================================
# 5. PUBLISHED RECOMMENDATION LIBRARY COVERAGE
# ============================================================

class TestPublishedLibraryCoverage(unittest.TestCase):

    def test_frozen_library_coverage(self):
        """
        Every published recommendation has a dedicated template.

        Inspect actual target_tactics and opening patterns instead
        of inferring combinations from recommendation IDs.
        """
        from companion.src.recommendation_engine import (
            load_verified_assets,
        )

        library, _, _, _ = load_verified_assets()

        adaptive = library["recommendations"]
        opening = library["opening_recommendations"]

        self.assertEqual(len(adaptive), 41)
        self.assertEqual(len(opening), 10)

        adaptive_groups = {
            normalize_tactics(message["target_tactics"])
            for message in adaptive
        }

        opening_groups = {
            normalize_tactics([
                code.strip()
                for code in message["pattern"].split("+")
            ])
            for message in opening
        }

        published_groups = adaptive_groups | opening_groups

        available_groups = {
            (code,) for code in TACTIC_INSTRUCTIONS
        } | set(COMBINATION_INSTRUCTIONS)

        # No currently published recommendation should need
        # the fallback for previously unseen combinations.
        missing = published_groups - available_groups

        self.assertFalse(
            missing,
            f"Missing published augmentation templates: {missing}",
        )

        published_combinations = {
            group for group in published_groups
            if len(group) > 1
        }

        self.assertEqual(
            published_combinations,
            set(COMBINATION_INSTRUCTIONS),
        )

        print("\nPUBLISHED AUGMENTATION COVERAGE")
        print(f"Adaptive messages: {len(adaptive)}")
        print(f"Opening messages: {len(opening)}")
        print(f"Individual templates: {len(TACTIC_INSTRUCTIONS)}")
        print(f"Combined templates: {len(COMBINATION_INSTRUCTIONS)}")
        print(f"Uncovered published patterns: {len(missing)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)