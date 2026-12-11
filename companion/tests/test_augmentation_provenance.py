"""
Regression tests for augmentation provenance and export privacy.

Validate submission metadata, provider attempt tracking,
historical preservation, retry isolation and text exclusion.

All tests operate on controlled conversation-state fixtures.
No hosted LLM requests or analytical inference are required.
"""

import json
import unittest
from hashlib import sha256

from companion.src.conversation_state import (
    create_conversation,
    submit_prompt,
    complete_turn,
    fail_turn,
)
from companion.src.event_log import (
    record_event,
    export_events,
    export_augmentation_metadata,
    export_latest_augmentation_attempt,
)
from companion.src.research_export import build_research_export
from companion.src.prompt_augmentation import AUGMENTATION_VERSION


# ============================================================
# 1. CONTROLLED CONVERSATION FIXTURE
# ============================================================

PRIVATE_PROMPT = "PRIVATE_USER_PROMPT_SENTINEL"
PRIVATE_RESPONSE = "PRIVATE_ASSISTANT_RESPONSE_SENTINEL"
PRIVATE_INSTRUCTION = "PRIVATE_AUGMENTATION_INSTRUCTION_SENTINEL"


def make_fixture():
    """Construct a submitted turn with captured augmentation."""
    state = create_conversation("test-session")
    events = []

    record_event(events, state, "conversation_started")

    turn = submit_prompt(state, PRIVATE_PROMPT)

    turn["augmentation_analysis"] = {
        "augmentation_version": AUGMENTATION_VERSION,
        "mode": "augmented",
        "status": "prepared",
        "task_id": state["task_id"],
        "task_position": 1,
        "source_position": 0,
        "recommendation_engine_version": "2.1.0",
        "recommendation_ids": ["OPEN-CTX"],
        "recommendation_groups": [
            {
                "recommendation_id": "OPEN-CTX",
                "role": "opening",
                "target_tactics": ["CTX"],
            }
        ],
        "target_tactics": ["CTX"],
        "instruction_groups": [["CTX"]],
        "instruction": PRIVATE_INSTRUCTION,
    }

    record_event(
        events,
        state,
        "prompt_submitted",
        turn=turn,
    )

    return state, events, turn


def make_attempt_metadata(acknowledged):
    """Construct controlled provider response metadata."""
    return {
        "model": "test-model",
        "augmentation_requested": True,
        "augmentation_acknowledged": acknowledged,
        "augmentation_instruction_bytes": len(
            PRIVATE_INSTRUCTION.encode("utf-8")
        ),
        "prompt_tokens": 150,
        "completion_tokens": 100,
        "total_tokens": 250,
    }


# ============================================================
# 2. AUGMENTATION PROVENANCE REGRESSION TESTS
# ============================================================

class TestAugmentationProvenance(unittest.TestCase):

    def test_submission_provenance(self):
        """Capture mode, recommendation identity and instruction hash."""
        _, events, turn = make_fixture()

        augmentation = events[-1]["augmentation"]

        self.assertEqual(augmentation["mode"], "augmented")
        self.assertEqual(augmentation["status"], "prepared")

        self.assertEqual(
            augmentation["recommendation_ids"],
            ["OPEN-CTX"],
        )

        self.assertEqual(
            augmentation["instruction_groups"],
            [["CTX"]],
        )

        self.assertEqual(
            augmentation["instruction_sha256"],
            sha256(
                PRIVATE_INSTRUCTION.encode("utf-8")
            ).hexdigest(),
        )

        self.assertEqual(
            augmentation["instruction_bytes"],
            len(PRIVATE_INSTRUCTION.encode("utf-8")),
        )

        self.assertNotIn("instruction", augmentation)

        # Verify that event records do not share mutable
        # recommendation lists with the source turn.
        turn["augmentation_analysis"]["target_tactics"].clear()

        self.assertEqual(
            augmentation["target_tactics"],
            ["CTX"],
        )

    def test_completed_attempt_metadata(self):
        """Capture provider acknowledgement and token consumption."""
        state, events, turn = make_fixture()

        turn["response_attempt_number"] = 1

        metadata = make_attempt_metadata(True)

        complete_turn(turn, PRIVATE_RESPONSE, metadata)

        record_event(
            events,
            state,
            "response_completed",
            turn=turn,
            metadata=metadata,
        )

        event = events[-1]

        self.assertTrue(event["augmentation_requested"])
        self.assertTrue(event["augmentation_acknowledged"])

        self.assertEqual(event["response_attempt"], 1)
        self.assertEqual(event["total_tokens"], 250)

        export = build_research_export(state, events)
        exported_turn = export["turns"][0]

        self.assertEqual(
            exported_turn["augmentation_analysis"]["mode"],
            "augmented",
        )

        self.assertTrue(
            exported_turn["response_metadata"][
                "augmentation_acknowledged"
            ]
        )

    def test_failed_attempt_and_retry_isolation(self):
        """Separate failed and successful attempts for the same turn."""
        state, events, turn = make_fixture()

        turn["response_attempt_number"] = 1

        failed_metadata = make_attempt_metadata(False)

        fail_turn(turn, "Controlled test failure.")

        turn["last_augmentation_attempt"] = {
            "response_attempt_number": 1,
            "augmentation_requested": True,
            "augmentation_acknowledged": False,
            "augmentation_instruction_bytes":
                failed_metadata["augmentation_instruction_bytes"],
        }

        record_event(
            events,
            state,
            "response_failed",
            turn=turn,
            metadata=failed_metadata,
            error_type="ControlledFailure",
        )

        failed_event = events[-1]

        self.assertTrue(failed_event["augmentation_requested"])
        self.assertFalse(
            failed_event["augmentation_acknowledged"]
        )

        exported_attempt = export_latest_augmentation_attempt(
            turn
        )

        self.assertEqual(
            exported_attempt["response_attempt_number"],
            1,
        )

        failed_export = build_research_export(state, events)

        self.assertFalse(
            failed_export["turns"][0][
                "last_augmentation_attempt"
            ]["augmentation_acknowledged"]
        )

        # Retry the same turn without reconstructing its prompt
        # or augmentation snapshot.
        turn["status"] = "pending"

        record_event(
            events,
            state,
            "response_retried",
            turn=turn,
        )

        turn["response_attempt_number"] = 2

        # Previous attempt metadata must not be attributed
        # to the newly initiated response attempt.
        self.assertIsNone(
            export_latest_augmentation_attempt(turn)
        )

        completed_metadata = make_attempt_metadata(True)

        complete_turn(
            turn,
            PRIVATE_RESPONSE,
            completed_metadata,
        )

        record_event(
            events,
            state,
            "response_completed",
            turn=turn,
            metadata=completed_metadata,
        )

        completed_event = events[-1]

        self.assertEqual(
            failed_event["turn_id"],
            completed_event["turn_id"],
        )

        self.assertEqual(
            failed_event["response_attempt"], 1
        )

        self.assertEqual(
            completed_event["response_attempt"], 2
        )

        self.assertFalse(
            failed_event["augmentation_acknowledged"]
        )

        self.assertTrue(
            completed_event["augmentation_acknowledged"]
        )

        self.assertEqual(
            failed_event["augmentation"]["instruction_sha256"],
            completed_event["augmentation"]["instruction_sha256"],
        )

    def test_discard_preserves_augmentation_history(self):
        """Discarding a turn must not erase captured provenance."""
        state, events, turn = make_fixture()

        record_event(
            events,
            state,
            "turn_discarded",
            turn=turn,
        )

        state["turns"].pop()

        export = build_research_export(state, events)

        self.assertEqual(len(export["turns"]), 0)

        discarded_event = next(
            event
            for event in export["events"]
            if event["event_type"] == "turn_discarded"
        )

        self.assertEqual(
            discarded_event["augmentation"][
                "recommendation_ids"
            ],
            ["OPEN-CTX"],
        )

    def test_missing_and_advisory_records(self):
        """Differentiate absent provenance from disabled augmentation."""
        self.assertIsNone(export_augmentation_metadata(None))

        state = create_conversation("test-session")
        turn = submit_prompt(state, PRIVATE_PROMPT)

        self.assertIsNone(
            export_augmentation_metadata(turn)
        )

        turn["augmentation_analysis"] = {
            "augmentation_version": AUGMENTATION_VERSION,
            "mode": "advisory",
            "status": "disabled",
            "instruction": "",
        }

        augmentation = export_augmentation_metadata(turn)

        self.assertEqual(augmentation["mode"], "advisory")
        self.assertEqual(augmentation["status"], "disabled")
        self.assertEqual(augmentation["instruction_bytes"], 0)
        self.assertIsNone(augmentation["instruction_sha256"])

    def test_export_excludes_private_text(self):
        """Exclude raw prompts, responses and augmentation instructions."""
        state, events, turn = make_fixture()

        turn["response_attempt_number"] = 1

        metadata = make_attempt_metadata(True)

        complete_turn(turn, PRIVATE_RESPONSE, metadata)

        record_event(
            events,
            state,
            "response_completed",
            turn=turn,
            metadata=metadata,
        )

        research_json = json.dumps(
            build_research_export(state, events),
            allow_nan=False,
        )

        event_json = export_events(events)

        for sentinel in (
            PRIVATE_PROMPT,
            PRIVATE_RESPONSE,
            PRIVATE_INSTRUCTION,
        ):
            self.assertNotIn(sentinel, research_json)
            self.assertNotIn(sentinel, event_json)


if __name__ == "__main__":
    unittest.main(verbosity=2)