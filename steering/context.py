
"""Episode-aware reconstruction of prediction-time conversation history."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


CONTEXT_FIELDS = [
    "HF_conversation_id",
    "episode_id",
    "turn_id",
    "user_source_index",
    "assistant_source_index",
    "user_prompt",
    "assistant_response",
]


class EpisodeContextStore:
    """Retrieve the dialogue available when a particular user prompt arrived."""

    def __init__(self, history: pa.Table | str | Path):
        # Accept Chapter 03's in-memory table or a published Parquet path.
        if isinstance(history, pa.Table):
            table = history
        else:
            table = pq.read_table(history, columns=CONTEXT_FIELDS)

        missing = set(CONTEXT_FIELDS) - set(table.column_names)
        if missing:
            raise ValueError(f"Missing context fields: {sorted(missing)}")

        # Sort once so each episode's exchanges are contiguous.
        self.table = table.select(CONTEXT_FIELDS).sort_by([
            ("episode_id", "ascending"),
            ("turn_id", "ascending"),
        ])

        self.positions = {}   # (episode_id, turn_id) -> table row
        self.starts = {}      # episode_id -> first table row
        self.parent_ids = {}  # episode_id -> original conversation
        last_turn = {}

        # Index only identifiers, not duplicated conversation text.
        keys = self.table.select([
            "HF_conversation_id", "episode_id", "turn_id"
        ]).to_pylist()

        for position, row in enumerate(keys):
            episode = row["episode_id"]
            turn = row["turn_id"]
            parent = row["HF_conversation_id"]
            key = (episode, turn)

            if key in self.positions:
                raise ValueError(f"Duplicate episode/turn: {key}")

            # History must contain complete episodes, starting at turn 1.
            if turn != last_turn.get(episode, 0) + 1:
                raise ValueError(f"Incomplete or unordered episode: {key}")

            if episode not in self.starts:
                self.starts[episode] = position
                self.parent_ids[episode] = parent
            elif self.parent_ids[episode] != parent:
                raise ValueError(f"Inconsistent parent conversation: {episode}")

            self.positions[key] = position
            last_turn[episode] = turn

    def build(self, episode_id: int, turn_id: int) -> dict:
        """Return earlier completed exchanges and the current user prompt."""
        key = (episode_id, turn_id)

        if key not in self.positions:
            raise KeyError(f"Unknown episode/turn: {key}")

        start = self.starts[episode_id]
        position = self.positions[key]

        # Include rows through the target turn, never later turns.
        records = self.table.slice(
            start, position - start + 1
        ).to_pylist()

        messages = []
        source_indices = []

        # Previous exchanges: both user prompt and assistant response.
        for record in records[:-1]:
            messages.extend([
                {"role": "user", "content": record["user_prompt"]},
                {"role": "assistant", "content": record["assistant_response"]},
            ])
            source_indices.extend([
                record["user_source_index"],
                record["assistant_source_index"],
            ])

        # Current turn: user prompt ONLY.
        current = records[-1]
        messages.append({
            "role": "user",
            "content": current["user_prompt"],
        })
        source_indices.append(current["user_source_index"])

        return {
            "episode_id": episode_id,
            "turn_id": turn_id,
            "HF_conversation_id": self.parent_ids[episode_id],
            "current_prompt": current["user_prompt"],
            "n_prior_exchanges": len(records) - 1,
            "messages": messages,
            "message_source_indices": source_indices,
        }

