"""SIADS 699 | Eight-category user-steering taxonomy and annotation guidance.

Unit: one user turn, interpreted using the preceding dialogue available at that turn.
Assign zero, one, or multiple labels for distinct, observable steering behaviors.
An assessed empty list means *no identified steering*; pending, uncertain, or
unreadable annotations must be tracked separately, not encoded as [].

This codebook operationalizes user steering, not satisfaction, task success,
frustration, or whether the assistant actually followed an instruction.

Version 1.0 replaced the provisional nine-label taxonomy.
Version 1.1 replaced Workflow Direction with Collaborative Task Management,
expanding coverage to decisions and commitments that advance an ongoing task.
Version 1.2 clarifies distinctions between task material and supplementary
context, problem definitions and response requirements, and immediate tasks
and broader goals. It also clarifies implicit correction and collaborative
workflow management.
Existing notebooks and annotations must be checked against the version used.
"""


from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

TAXONOMY_VERSION = "1.2.0"


# These eight IDs match the revised `refactored_steering_labels` pilot column.
# Version 1.1 replaced workflow_direction with
# collaborative_task_management.
# Version 1.2 refines the definitions without changing label IDs.
# Existing annotations may need review under the revised guidance.
#
# Each category contains its definition and the existing exclusion rule.

LABEL_DEFINITIONS: dict[str, dict[str, str]] = {
    "goal_specification": {
        "definition": (
            "Explicitly states, reiterates, or changes a broader goal or intended "
            "outcome beyond completing the immediate task or producing its deliverable."
        ),
        "exclude": (
            "A bare request to write, find, explain, calculate, or create something; "
            "repeating an immediate task without communicating a broader objective. "
            "A broader goal may be stated on the first turn."
        ),
    },
    "context_provision": {
        "definition": (
            "Supplies supplementary information relevant to the immediate task or "
            "established interaction, such as background facts, evidence, examples, "
            "environment details, or missing information."
        ),
        "exclude": (
            "The baseline problem statement or source material that merely defines "
            "what the assistant is being asked to process. Code, equations, and "
            "documents qualify only when they supplement the task rather than "
            "simply constitute its object. Turn position alone is not decisive."
        ),
    },
    "requirements_constraints": {
        "definition": (
            "Specifies conditions governing how an answer should be produced or "
            "what the response, deliverable, or solution process must satisfy, "
            "including length, format, required content, quality, scope, or method."
        ),
        "exclude": (
            "Conditions that merely define the problem or subject of the task, "
            "rather than imposing requirements on the answer or solution process."
        ),
    },
    "clarification_elaboration": {
        "definition": (
            "Requests further explanation, detail, or understanding of something "
            "already discussed, or meaningfully deepens an ongoing inquiry."
        ),
        "exclude": (
            "A merely related but independent question that does not meaningfully "
            "develop the existing discussion."
        ),
    },
    "correction_revision": {
        "definition": (
            "Explicitly or implicitly corrects, repairs, redirects, or iteratively "
            "refines existing work or an earlier instruction, or signals that an "
            "answer, attempted solution, or misunderstanding needs to be addressed. "
            "An explicit change request or factual error is not required."
        ),
        "exclude": (
            "A neutral request for explanation or additional understanding without "
            "a corrective or revisionary function."
        ),
    },
    "approach_exploration_brainstorming": {
        "definition": (
            "Generates, considers, or compares possible ideas, options, methods, "
            "or solution directions."
        ),
        "exclude": (
            "Requests execution of one already-selected approach without exploring "
            "alternatives."
        ),
    },
    "verification_challenge": {
        "definition": (
            "Questions, evaluates, requests verification of, or explicitly challenges "
            "the accuracy, reasoning, evidence, or assumptions behind an existing "
            "answer or claim."
        ),
        "exclude": (
            "Only requests a change or further explanation without evaluating or "
            "questioning a claim. Verification and correction may co-occur."
        ),
    },
    "collaborative_task_management": {
        "definition": (
            "Manages how an ongoing collaborative task proceeds by organizing or "
            "sequencing the shared workflow, directing its next stages, or selecting, "
            "committing to, or enacting an approach discussed earlier."
        ),
        "exclude": (
            "An ordinary task request or method specification for a single response "
            "without evidence of collaborative workflow direction; exploring options "
            "without committing to one; or merely asking how an approach works."
        ),
    },
}


STEERING_LABELS: tuple[str, ...] = tuple(LABEL_DEFINITIONS)
NO_STEERING: tuple[str, ...] = ()

# Core annotation principles, including guidance for handling
# missing, uncertain, or unreviewed annotations.
ANNOTATION_PRINCIPLES: tuple[str, ...] = (
    "Label observable behavior using the current user turn and preceding dialogue; "
    "do not infer unstated intentions or use future outcomes.",

    "Assign multiple labels when each describes a distinct observable behavior; "
    "do not infer one label merely from the presence of another.",

    "An ordinary request to create, explain, calculate, find, or write something "
    "does not automatically constitute steering; assign [] when no category applies.",

    "Interpret each turn in its conversational context rather than using "
    "keywords or topic similarity alone.",

    "Flag genuinely ambiguous cases for review instead of forcing certainty.",

    "Keep pending, uncertain, and unreviewed statuses separate from an "
    "assessed empty label set.",
)

# Practical distinctions established during taxonomy refinement.
# Multiple categories may apply when both decision tests are satisfied.

BOUNDARY_RULES: dict[str, str] = {
    "context_vs_requirements": (
        "Context adds useful background or details about the task. "
        "Requirements specify what the answer must include or how it must "
        "be produced. Neither applies automatically to the problem itself."
    ),
    "elaboration_vs_revision": (
        "Elaboration asks for more explanation or detail. Revision asks "
        "the assistant to fix, change, or improve something already discussed."
    ),
    "verification_vs_revision": (
        "Verification checks whether an answer or claim is correct. "
        "Revision signals that something needs to be fixed or changed. "
        "Both can apply to the same turn."
    ),
    "goal_vs_new_task": (
        "A Goal explains what the user is ultimately trying to achieve "
        "beyond the immediate request. Simply asking the assistant to "
        "complete a task is not a Goal. Goals can appear on any turn."
    ),
    "constraint_vs_elaboration": (
        "Requirements specify what the answer must include or how much "
        "detail it should contain. Elaboration asks for deeper explanation "
        "or understanding of something already discussed. A number that "
        "simply defines a math problem is not a Requirement."
    ),
    "requirements_vs_revision": (
        "Requirements set conditions for the answer. Revision changes "
        "or corrects earlier work or instructions. Both apply when the "
        "user changes a requirement or asks for a revision with new conditions."
    ),
    "exploration_vs_collaborative_management": (
        "Exploration considers or compares possible approaches. Collaborative "
        "Task Management decides how to move forward with an ongoing task, "
        "including choosing an approach, setting priorities, or planning next "
        "steps. Both can apply when the user explores options and makes a decision."
    ),
    "collaborative_management_vs_ordinary_task": (
        "Collaborative Task Management organizes an ongoing shared task, "
        "such as deciding what to do first or what to work on next. "
        "Giving instructions for a single answer does not qualify."
    ),
    "verification_vs_collaborative_management": (
        "Verification asks whether something is correct. Collaborative "
        "Task Management directs how the checking should proceed as part "
        "of ongoing work. Both can apply."
    ),
    "context_vs_task_material": (
        "Code, articles, equations, and other materials are not automatically "
        "Context. If the material is simply what the assistant must work on, "
        "it is part of the task. If it adds information to help with a task, "
        "it is Context. This applies to first turns and follow-up turns."
    ),
    "elaboration_vs_independent_followup": (
        "Elaboration builds on an earlier discussion by asking for more "
        "explanation or detail. A new question on a related topic does not "
        "automatically qualify."
    ),
    "no_steering_vs_uncertainty": (
        "No Steering means the turn was reviewed and none of the eight "
        "categories applies. If the annotator is unsure, flag it for review "
        "instead of labeling it No Steering."
    ),
}


# Explicit conversion from historical taxonomy IDs.
# Migration preserves category mappings, not semantic correctness.
LEGACY_LABEL_MAP: dict[str, str] = {
    "goal_specification": "goal_specification",
    "context_provision": "context_provision",
    "requirement_specification": "requirements_constraints",
    "requirements_specification": "requirements_constraints",
    "iterative_refinement": "clarification_elaboration",
    "iterative_refinements": "clarification_elaboration",
    "repair/correction": "correction_revision",
    "approach_exploration": "approach_exploration_brainstorming",
    "verification": "verification_challenge",    
    "execution_orchestration": "collaborative_task_management",
    "task_decomposition": "collaborative_task_management",
    "workflow_direction": "collaborative_task_management",
}

AnnotationStatus = Literal[
    "pending", "annotated", "needs_review", "adjudicated"
]

ANNOTATION_STATUSES: tuple[str, ...] = (
    "pending",
    "annotated",
    "needs_review",
    "adjudicated",
)


def is_valid_label(label: str) -> bool:
    """Check membership in the current eight-label taxonomy only."""
    return label in LABEL_DEFINITIONS


def validate_labels(labels: Iterable[str]) -> list[str]:
    """Validate, deduplicate, and return IDs in canonical taxonomy order.

    [] is valid for an explicitly assessed no-steering turn.
    Review status must be recorded separately.
    """
    if isinstance(labels, (str, bytes)):
        raise TypeError(
            "labels must be an iterable of label IDs, not a string"
        )

    selected = list(labels)

    if any(not isinstance(label, str) for label in selected):
        raise TypeError("each label must be a string")

    invalid = sorted(set(selected) - set(LABEL_DEFINITIONS))
    if invalid:
        raise ValueError(f"Unknown steering label(s): {invalid}")

    chosen = set(selected)
    return [
        label for label in STEERING_LABELS
        if label in chosen
    ]


def is_no_steering(labels: Iterable[str]) -> bool:
    """Check for an empty label set; review status is managed separately."""
    return not validate_labels(labels)


def migrate_legacy_labels(labels: Iterable[str]) -> list[str]:
    """Translate historical taxonomy IDs to the current eight categories.

    Accepts the provisional taxonomy IDs and the retired v1.0
    workflow_direction ID. Migration preserves existing judgments;
    it does not discover additional CTM examples or adjudicate labels.
    """
    if isinstance(labels, (str, bytes)):
        raise TypeError(
            "labels must be an iterable of label IDs, not a string"
        )

    old = list(labels)

    if any(not isinstance(label, str) for label in old):
        raise TypeError("each label must be a string")

    unknown = sorted(set(old) - set(LEGACY_LABEL_MAP))
    if unknown:
        raise ValueError(f"Unknown legacy label(s): {unknown}")

    return validate_labels(
        LEGACY_LABEL_MAP[label] for label in old
    )

def taxonomy_prompt_text(include_guidance: bool = True) -> str:
    """Format definitions and optional decision guidance for annotation."""
    lines = [f"Taxonomy version: {TAXONOMY_VERSION}"]

    lines.extend(
        f"- {label}: {entry['definition']}"
        for label, entry in LABEL_DEFINITIONS.items()
    )

    if include_guidance:
        lines.append("\nAnnotation principles:")
        lines.extend(
            f"- {item}" for item in ANNOTATION_PRINCIPLES
        )

        lines.append("\nCategory exclusion guidance:")
        for label, entry in LABEL_DEFINITIONS.items():
            lines.append(
                f"- {label}: EXCLUDE {entry['exclude']}"
            )

        lines.append("\nBoundary decisions:")
        lines.extend(
            f"- {rule}" for rule in BOUNDARY_RULES.values()
        )

    return "\n".join(lines)


def taxonomy_as_records(
    include_guidance: bool = False,
) -> list[dict[str, str]]:
    """Return annotation records; preserve the original schema by default."""
    records = []

    for label, entry in LABEL_DEFINITIONS.items():
        record = {
            "label": label,
            "definition": entry["definition"],
        }

        if include_guidance:
            record["exclude"] = entry["exclude"]

        records.append(record)

    return records


__all__ = [
    "TAXONOMY_VERSION",
    "LABEL_DEFINITIONS",
    "STEERING_LABELS",
    "NO_STEERING",
    "ANNOTATION_PRINCIPLES",
    "BOUNDARY_RULES",
    "LEGACY_LABEL_MAP",
    "ANNOTATION_STATUSES",
    "AnnotationStatus",
    "is_valid_label",
    "validate_labels",
    "is_no_steering",
    "migrate_legacy_labels",
    "taxonomy_prompt_text",
    "taxonomy_as_records",
]
