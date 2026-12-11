"""
Regression tests for submission-time augmentation presentation.

Validate workspace visibility, recommendation availability,
analytical boundaries and preservation of captured instructions.

No hosted inference or Streamlit rendering is required.
"""

import unittest

from copy import deepcopy

from companion.src.conversation_state import (
    create_conversation,
    start_new_task,
    submit_prompt,
)

from companion.src.augmentation_ui import (
    capture_presentation,
    prepare_submission_augmentation,
)


# ============================================================
# 1. CONTROLLED PRESENTATION FIXTURE
# ============================================================

def make_workspace():
    """Construct a completed turn with two displayed recommendations."""
    state = create_conversation("test-session")

    record = {
        "engine_version": "2.1.0",
        "task_id": state["task_id"],
        "position": 1,
        "guidance_for_position": 2,
        "status": "ready",
        "selected_ids": ["PRIMARY-CLA", "SECONDARY-CTX-REQ"],
        "displayed_ids": ["PRIMARY-CLA", "SECONDARY-CTX-REQ"],
        "messages": [
            {
                "role": "primary",
                "recommendation_id": "PRIMARY-CLA",
                "target_tactics": ["CLA"],
            },
            {
                "role": "supplementary",
                "recommendation_id": "SECONDARY-CTX-REQ",
                "target_tactics": ["CTX", "REQ"],
            },
        ],
    }

    state["turns"].append({
        "task_id": state["task_id"],
        "task_position": 1,
        "conversation_position": 1,
        "status": "complete",
        "recommendation_analysis": record,
    })

    presentation = capture_presentation(
        state,
        record,
        "Desktop",
    )

    return state, record, presentation


def prepare(
    state,
    presentation,
    *,
    mode="augmented",
    layout_mode="Desktop",
    allow_visible=True,
):
    """Invoke the production submission helper."""
    return prepare_submission_augmentation(
        state,
        mode=mode,
        layout_mode=layout_mode,
        presentation=presentation,
        allow_visible=allow_visible,
    )


# ============================================================
# 2. PRESENTATION INTEGRATION TESTS
# ============================================================

class TestAugmentationPresentation(unittest.TestCase):

    def test_both_visible_recommendations(self):
        """Both presented recommendations contribute to augmentation."""
        state, record, presentation = make_workspace()

        snapshot = prepare(state, presentation)

        self.assertEqual(snapshot["status"], "prepared")

        self.assertEqual(
            snapshot["recommendation_ids"],
            record["selected_ids"],
        )

        self.assertEqual(
            snapshot["instruction_groups"],
            [["CLA"], ["CTX", "REQ"]],
        )

    def test_hidden_workspace_guidance(self):
        """Historical exposure must not authorize hidden guidance."""
        state, _, presentation = make_workspace()

        snapshot = prepare(
            state,
            presentation,
            allow_visible=False,
        )

        self.assertEqual(
            snapshot["status"],
            "no_visible_guidance",
        )

        self.assertEqual(snapshot["instruction"], "")

    def test_layout_change(self):
        """Do not reuse a presentation from a different workspace."""
        state, _, presentation = make_workspace()

        snapshot = prepare(
            state,
            presentation,
            layout_mode="Mobile",
        )

        self.assertEqual(snapshot["instruction"], "")

    def test_new_task_boundary(self):
        """A new analytical task cannot inherit previous guidance."""
        state, _, presentation = make_workspace()

        start_new_task(state)

        snapshot = prepare(state, presentation)

        self.assertEqual(snapshot["task_position"], 1)
        self.assertEqual(snapshot["instruction"], "")

    def test_no_preceding_presentation(self):
        """Selection and cumulative exposure do not imply visibility."""
        state, _, _ = make_workspace()

        snapshot = prepare(state, None)

        self.assertEqual(
            snapshot["status"],
            "no_visible_guidance",
        )

    def test_advisory_mode(self):
        """Advisory mode retains ordinary conversational behavior."""
        state, _, presentation = make_workspace()

        snapshot = prepare(
            state,
            presentation,
            mode="advisory",
        )

        self.assertEqual(snapshot["status"], "disabled")
        self.assertEqual(snapshot["instruction"], "")

    def test_submission_preserves_prompt_and_snapshot(self):
        """Submission captures instructions independently of later changes."""
        state, record, presentation = make_workspace()

        snapshot = prepare(state, presentation)
        captured = deepcopy(snapshot)

        original_prompt = "How should we approach the analysis?"

        turn = submit_prompt(state, original_prompt)
        turn["augmentation_analysis"] = snapshot

        # Subsequent presentation or recommendation changes
        # must not alter the submitted turn.
        record["displayed_ids"].clear()
        presentation["visible_ids"].clear()

        self.assertEqual(
            turn["user_prompt"],
            original_prompt,
        )

        self.assertEqual(
            turn["augmentation_analysis"],
            captured,
        )

        self.assertEqual(turn["task_position"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)