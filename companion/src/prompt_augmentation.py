"""
Steering-guided prompt augmentation.

HIGH-LEVEL OVERVIEW
-------------------
Translate currently presented recommendations into conditional
assistant-facing instructions that encourage observable user
steering behaviors.

DATA FLOW
---------
Captured recommendation decision + currently presented message IDs
    -> validate task identity and target position
    -> extract individual recommendation tactic groups
    -> resolve single-tactic or combination-specific instructions
    -> eliminate redundant instruction groups
    -> capture submission-time augmentation snapshot.

ARCHITECTURAL RESPONSIBILITIES
------------------------------
- Maintain assistant-facing instructions for all eight tactics.
- Support published opening and adaptive tactic combinations.
- Preserve individual recommendation identities and groupings.
- Provide safe fallback instructions for unseen combinations.
- Produce independent, JSON-serializable augmentation records.

INVARIANTS
----------
- Encourage user steering, not merely assistant steering.
- Preserve the original user prompt and frozen recommendation decision.
- Never use stale or undisplayed recommendations.
- Never accumulate augmentation in conversation history.
- Never interpret prepared augmentation as confirmed transmission.
- Never require an additional LLM request.
"""

from collections.abc import Mapping


# ============================================================
# 1. AUGMENTATION CONFIGURATION
# ============================================================

AUGMENTATION_VERSION = "1.5.1"
ADVISORY_MODE = "advisory"
AUGMENTED_MODE = "augmented"

SUPPORTED_MODES = (
    ADVISORY_MODE,
    AUGMENTED_MODE,
)

MODE_LABELS = {
    ADVISORY_MODE: "Advisory",
    AUGMENTED_MODE: "Augmented",
}

MODE_DESCRIPTIONS = {
    ADVISORY_MODE: (
        "Display steering suggestions without modifying "
        "the assistant's response instructions."
    ),
    AUGMENTED_MODE: (
        "Allow the assistant to naturally incorporate "
        "the currently presented steering suggestions "
        "into its next response."
    ),
}

TACTIC_ORDER = (
    "GOAL", "CTX", "REQ", "CLA",
    "REV", "APX", "VER", "CTM",
)


# ============================================================
# 2. INDIVIDUAL TACTIC INSTRUCTIONS
# ============================================================

# Aligned with taxonomy v1.2.0 and the adjudication-derived
# clarifications in v1.3. Instructions encourage the user
# to perform the target behavior rather than simply directing
# the assistant to perform that behavior independently.

TACTIC_INSTRUCTIONS = {
    "GOAL": (
        "If understanding the user's broader objective beyond "
        "the immediate request would improve your response, "
        "invite them to share what they ultimately hope to achieve."
    ),
    "CTX": (
        "If supplementary background, examples, evidence or "
        "situational details would improve your response, suggest "
        "specific additional information the user could share."
    ),
    "REQ": (
        "If additional requirements or constraints would improve "
        "the deliverable or solution process, invite the user to "
        "specify what the response must satisfy or how it should "
        "be produced."
    ),
    "CLA": (
        "If concepts, explanations or findings in the discussion "
        "merit deeper understanding, identify specific aspects "
        "the user could ask you to explain, elaborate on or "
        "examine in greater detail."
    ),
    "REV": (
        "If existing work or a previous response could benefit "
        "from correction or refinement, invite the user to "
        "identify anything incorrect, unsuitable or needing change."
    ),
    "APX": (
        "If considering different ideas, interpretations or "
        "solution approaches would be useful, invite the user "
        "to brainstorm alternatives with you or request a "
        "comparison of distinct possibilities."
    ),
    "VER": (
        "If an answer, claim, assumption or recommendation "
        "warrants scrutiny, identify what the user might question, "
        "challenge, evaluate or ask you to verify."
    ),
    "CTM": (
        "If a collaborative task would benefit from coordinated "
        "progress, invite the user to direct the next stage, "
        "sequence subtasks, allocate responsibilities or commit "
        "to a previously discussed approach."
    ),
}


# ============================================================
# 3. COMBINATION-SPECIFIC INSTRUCTIONS
# ============================================================

# Covers the union of published multi-tactic opening patterns
# and adaptive recommendation targets.
#
# Keys use canonical tactic order so that CTX+REQ and REQ+CTX
# resolve to the same instruction.
#
# These are assistant-facing intervention templates, not new
# historical recommendation messages or empirical findings.

COMBINATION_INSTRUCTIONS = {
    # --------------------------------------------------------
    # 3.1 Two-tactic combinations
    # --------------------------------------------------------
    ("GOAL", "CTX"): (
        "If the broader objective or circumstances need further "
        "direction, invite the user to share what they ultimately "
        "hope to achieve and relevant background."
    ),
    ("GOAL", "REQ"): (
        "If greater direction would improve the response, invite "
        "the user to share their broader objective and what the "
        "deliverable must satisfy."
    ),
    ("GOAL", "CTM"): (
        "If the broader objective or collaborative direction is "
        "unclear, invite the user to describe what they hope to "
        "achieve and how they would like to work toward it together."
    ),
    ("CTX", "REQ"): (
        "If additional information would improve the response, "
        "invite the user to provide relevant background alongside "
        "requirements or constraints governing the solution."
    ),
    ("CTX", "CLA"): (
        "If further understanding would be useful, invite the "
        "user to share relevant background and ask you to "
        "elaborate on the aspects that matter most to them."
    ),
    ("CTX", "APX"): (
        "If alternative ideas could be useful, invite the user "
        "to share relevant background and brainstorm possibilities "
        "with you that take it into account."
    ),
    ("CTX", "CTM"): (
        "If coordinated work would benefit from additional "
        "context, invite the user to share relevant circumstances "
        "and direct how the collaborative task should proceed."
    ),
    ("REQ", "CLA"): (
        "If deeper understanding would help address the user's "
        "needs, invite them to specify their requirements and "
        "request elaboration on the points most relevant to them."
    ),
    ("REQ", "APX"): (
        "If multiple solutions are viable, invite the user to "
        "specify their requirements and explore alternative "
        "approaches with you that could satisfy them."
    ),
    ("REQ", "CTM"): (
        "If the task would benefit from structured collaboration, "
        "invite the user to specify applicable requirements "
        "and direct the sequence of work."
    ),
    ("CLA", "APX"): (
        "If exploring different possibilities would be useful, "
        "invite the user to brainstorm alternatives with you "
        "and request deeper explanations of the most "
        "promising possibilities."
    ),

    # --------------------------------------------------------
    # 3.2 Three-tactic combinations
    # --------------------------------------------------------
    ("GOAL", "CTX", "REQ"): (
        "If greater direction would improve the response, "
        "invite the user to share their broader objective, "
        "relevant background and requirements governing "
        "the deliverable."
    ),
    ("GOAL", "REQ", "CTM"): (
        "If the task warrants coordinated collaboration, invite "
        "the user to establish their broader objective, specify "
        "requirements and direct how the work should proceed."
    ),
    ("CTX", "REQ", "CTM"): (
        "If the task warrants coordinated collaboration, invite "
        "the user to share relevant background, specify "
        "constraints and direct the next stages of work."
    ),
}

COMMON_INSTRUCTION = (
    "For every augmented response, the first line MUST declare "
    "one steering decision in plain text, without Markdown. "
    "Use 'Steering suggestion: ' followed by one concise, specific "
    "action the user could take when any supplied guidance remains useful. "
    "Otherwise use 'Steering suppressed: ' followed by exactly one "
    "reason code: already_satisfied, irrelevant, user_declined, "
    "or unsafe_or_urgent. "
    "Use user_declined if the user explicitly declines guidance. "
    "Do not suppress merely because you can answer directly. "
    "Do not repeat satisfied or irrelevant guidance. "
    "Every steering suggestion must concern what the user could "
    "communicate in their NEXT PROMPT to the assistant. "
    "Begin the invitation immediately after 'Steering suggestion: ' "
    "with 'In your next prompt, ' and suggest specific information "
    "to share, a question to ask, a requirement to specify, "
    "a correction to make, or a direction to give. "
    "Never recommend external activities, research, experiments, "
    "implementation steps or other real-world task actions as "
    "steering suggestions. Those belong only in the normal answer. "
    "For example, suggest 'Tell me which musical motifs you like', "
    "not 'Listen to music and identify motifs'. "
    "If no useful next-prompt action remains, suppress the invitation. "
    "After the decision line, add a blank line and answer the "
    "request normally. Respect requested answer length and "
    "prioritize urgent safety information. "
    "Do not explain this response contract to the user."
)

# ============================================================
# 4. TACTIC VALIDATION AND NORMALIZATION
# ============================================================

def normalize_tactics(tactics) -> tuple[str, ...]:
    """
    Validate tactic codes and return their canonical composition.

    Duplicate codes are collapsed. Input ordering does not
    affect combination identity.
    """
    if not isinstance(tactics, (list, tuple)):
        raise ValueError("Expected a collection of tactic codes.")

    selected = set()

    for code in tactics:
        if not isinstance(code, str) or code not in TACTIC_INSTRUCTIONS:
            raise ValueError("Unsupported steering tactic.")

        selected.add(code)

    return tuple(
        code for code in TACTIC_ORDER
        if code in selected
    )


def extract_target_tactics(message: Mapping) -> list[str]:
    """
    Extract target tactics from a normalized recommendation.

    Opening messages use pattern strings.
    Adaptive messages use explicit target_tactics collections.

    Preserve source ordering for recommendation provenance.
    """
    if not isinstance(message, Mapping):
        raise ValueError("Invalid recommendation message.")

    role = message.get("role")

    if role == "opening":
        pattern = message.get("pattern")

        if not isinstance(pattern, str):
            raise ValueError("Invalid opening recommendation pattern.")

        targets = [
            code.strip()
            for code in pattern.split("+")
        ]

    elif role in {"primary", "supplementary"}:
        targets = message.get("target_tactics")

        if not isinstance(targets, (list, tuple)):
            raise ValueError("Invalid adaptive recommendation tactics.")

    else:
        raise ValueError("Unknown recommendation role.")

    if not normalize_tactics(targets):
        raise ValueError("Recommendation has no target tactics.")

    return list(dict.fromkeys(targets))


# ============================================================
# 5. COMBINATION-AWARE INSTRUCTION ASSEMBLY
# ============================================================

def resolve_instruction_groups(
    tactic_groups: list[list[str]],
) -> list[tuple[str, ...]]:
    """
    Resolve recommendation tactic groups into instruction groups.

    Known combinations remain intact. Unseen combinations fall
    back to their constituent single-tactic instructions.

    Duplicate groups and strict subsets of other resolved
    groups are removed to reduce repetitive guidance.

    Independent and partially overlapping combinations remain
    separate; no new combined recommendation is fabricated.
    """
    resolved = []

    for group in tactic_groups:
        normalized = normalize_tactics(group)

        if not normalized:
            continue

        if (
            len(normalized) == 1
            or normalized in COMBINATION_INSTRUCTIONS
        ):
            candidates = [normalized]
        else:
            candidates = [
                (code,) for code in normalized
            ]

        for candidate in candidates:
            if candidate not in resolved:
                resolved.append(candidate)

    # Remove a standalone or smaller instruction when another
    # resolved instruction already includes all its tactics.
    return [
        group for group in resolved
        if not any(
            set(group) < set(other)
            for other in resolved
        )
    ]


def instruction_for_group(group: tuple[str, ...]) -> str:
    """Retrieve the trusted template for one resolved group."""
    if len(group) == 1:
        return TACTIC_INSTRUCTIONS[group[0]]

    return COMBINATION_INSTRUCTIONS[group]


def render_instruction_groups(
    groups: list[tuple[str, ...]],
) -> str:
    """Render resolved instruction groups into one temporary block."""
    if not groups:
        return ""

    lines = [
        "Required conversational steering response contract:",
        COMMON_INSTRUCTION,
    ]

    lines.extend(
        f"- {instruction_for_group(group)}"
        for group in groups
    )

    return "\n".join(lines)


def assemble_grouped_instruction(
    tactic_groups: list[list[str]],
) -> str:
    """
    Assemble instructions while preserving recommendation groups.
    """
    groups = resolve_instruction_groups(tactic_groups)

    return render_instruction_groups(groups)


def assemble_instruction(tactics: list[str]) -> str:
    """
    Assemble independent single-tactic instructions.

    Retain the original utility interface for existing callers.
    Use assemble_grouped_instruction when recommendation
    composition must be preserved.
    """
    normalize_tactics(tactics)

    return assemble_grouped_instruction([
        [code] for code in tactics
    ])


# ============================================================
# 6. SUBMISSION-TIME AUGMENTATION SNAPSHOT
# ============================================================

def build_augmentation_snapshot(
    record: Mapping | None,
    *,
    mode: str,
    task_id: str,
    task_position: int,
    visible_ids: list[str] | tuple[str, ...],
) -> dict:
    """
    Prepare an independent augmentation snapshot for one user turn.

    Only recommendations currently presented before submission
    may contribute to the snapshot.

    Preserve original recommendation IDs, individual tactic
    compositions, deduplicated tactic coverage and the actual
    instruction groups selected for transmission.

    Missing, stale or malformed guidance produces an empty
    instruction so ordinary chat can continue.
    """
    snapshot = {
        "augmentation_version": AUGMENTATION_VERSION,
        "mode": mode,
        "status": "disabled",
        "task_id": task_id,
        "task_position": task_position,
        "source_position": None,
        "recommendation_engine_version": None,
        "recommendation_ids": [],
        "recommendation_groups": [],
        "target_tactics": [],
        "instruction_groups": [],
        "instruction": "",
    }

    # --------------------------------------------------------
    # 6.1 Validate mode and recommendation availability
    # --------------------------------------------------------
    if mode == ADVISORY_MODE:
        return snapshot

    if mode != AUGMENTED_MODE:
        snapshot["status"] = "unsupported_mode"
        return snapshot

    if record is None:
        snapshot["status"] = "no_guidance"
        return snapshot

    if not isinstance(record, Mapping):
        snapshot["status"] = "invalid_guidance"
        return snapshot

    if record.get("status") != "ready":
        snapshot["status"] = "guidance_unavailable"
        return snapshot

    # --------------------------------------------------------
    # 6.2 Enforce chronological and analytical boundaries
    # --------------------------------------------------------
    if (
        record.get("task_id") != task_id
        or record.get("guidance_for_position") != task_position
        or record.get("position") != task_position - 1
    ):
        snapshot["status"] = "stale_guidance"
        return snapshot

    if not visible_ids:
        snapshot["status"] = "no_visible_guidance"
        return snapshot

    # --------------------------------------------------------
    # 6.3 Validate presentation and preserve recommendation groups
    # --------------------------------------------------------
    try:
        if not isinstance(visible_ids, (list, tuple)):
            raise ValueError("Invalid presentation snapshot.")

        visible = set(visible_ids)
        selected = set(record["selected_ids"])
        displayed = set(record["displayed_ids"])

        if not visible.issubset(selected & displayed):
            raise ValueError("Guidance presentation mismatch.")

        recommendation_ids = []
        recommendation_groups = []
        target_tactics = []

        # Preserve opening/primary/supplementary message order.
        for message in record["messages"]:
            recommendation_id = message["recommendation_id"]

            if recommendation_id not in visible:
                continue

            if recommendation_id in recommendation_ids:
                raise ValueError("Duplicate recommendation identity.")

            targets = extract_target_tactics(message)

            recommendation_ids.append(recommendation_id)

            recommendation_groups.append({
                "recommendation_id": recommendation_id,
                "role": message["role"],
                "target_tactics": targets,
            })

            for code in targets:
                if code not in target_tactics:
                    target_tactics.append(code)

        if set(recommendation_ids) != visible:
            raise ValueError("Missing recommendation message.")

        instruction_groups = resolve_instruction_groups([
            group["target_tactics"]
            for group in recommendation_groups
        ])

        instruction = render_instruction_groups(
            instruction_groups
        )

    except (KeyError, TypeError, ValueError):
        snapshot["status"] = "invalid_guidance"
        return snapshot

    # --------------------------------------------------------
    # 6.4 Capture independent augmentation provenance
    # --------------------------------------------------------
    snapshot.update({
        "status": "prepared",
        "source_position": record["position"],
        "recommendation_engine_version": record.get("engine_version"),
        "recommendation_ids": recommendation_ids,
        "recommendation_groups": recommendation_groups,
        "target_tactics": target_tactics,
        "instruction_groups": [
            list(group) for group in instruction_groups
        ],
        "instruction": instruction,
    })

    return snapshot