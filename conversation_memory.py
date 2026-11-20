"""Conversation memory and token-budgeted history trimming for the Research Hub.

Two responsibilities:

1. ``SessionStore`` persists per-session conversation turns in SQLite so follow-up
   research topics (e.g. "now compare it with its competitors") keep their context,
   even across server restarts.
2. ``trim_history`` fits the stored turns into a fixed token budget before they are
   injected into an LLM prompt, so memory never blows the context window or the
   provider's per-minute token limits.

Token counting uses ``tiktoken`` (cl100k_base) when available. That encoding is not the
exact Llama-3 tokenizer, so counts are approximate; the default budget leaves generous
headroom for that. If ``tiktoken`` (or its encoding file) is unavailable, counting falls
back to a ~4 characters-per-token estimate. The module has no heavy imports so the API
can still boot instantly.
"""

import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

# Tunable via environment variables.
HISTORY_TOKEN_BUDGET = int(os.environ.get("HISTORY_TOKEN_BUDGET", "1500"))
TURN_TOKEN_CAP = int(os.environ.get("TURN_TOKEN_CAP", "350"))
MAX_STORED_TURNS = int(os.environ.get("MAX_STORED_TURNS", "40"))

TRUNCATION_MARKER = " ...[truncated]"
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

Turn = Dict[str, str]
TokenCounter = Callable[[str], int]

_encoder = None
_encoder_unavailable = False


def _get_encoder():
    """Lazily load the tiktoken encoder once; remember if it is unavailable."""
    global _encoder, _encoder_unavailable
    if _encoder is not None or _encoder_unavailable:
        return _encoder
    try:
        import tiktoken

        _encoder = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _encoder_unavailable = True
    return _encoder


def count_tokens(text: str) -> int:
    """Approximate token count (tiktoken cl100k_base, else ~4 chars per token)."""
    if not text:
        return 0
    encoder = _get_encoder()
    if encoder is not None:
        return len(encoder.encode(text, disallowed_special=()))
    return (len(text) + 3) // 4


def truncate_to_tokens(
    text: str, max_tokens: int, count: TokenCounter = count_tokens
) -> str:
    """Cut ``text`` so it fits in ``max_tokens`` (marker included)."""
    if max_tokens <= 0:
        return ""
    if count(text) <= max_tokens:
        return text
    # Binary-search the longest prefix that still fits once the marker is appended.
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if count(text[:mid].rstrip() + TRUNCATION_MARKER) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + TRUNCATION_MARKER


def validate_session_id(session_id: str) -> str:
    """Return the session id if it is safe to use as a key, else raise ValueError."""
    if not session_id or not SESSION_ID_PATTERN.match(session_id):
        raise ValueError(
            "session_id must be 1-64 characters: letters, digits, '-' or '_'"
        )
    return session_id


def role_label(role: str) -> str:
    return "User: " if role == "user" else "Assistant: "


def format_turn(turn: Turn) -> str:
    return f"{role_label(turn['role'])}{turn['content']}"


@dataclass
class TrimResult:
    turns: List[Turn] = field(default_factory=list)  # chronological, content capped
    tokens: int = 0  # tokens used by the kept turns
    dropped: int = 0  # older turns that did not fit the budget
    truncated: int = 0  # kept turns that were shortened to the per-turn cap


def trim_history(
    turns: List[Turn],
    budget: int = HISTORY_TOKEN_BUDGET,
    per_turn_cap: int = TURN_TOKEN_CAP,
    count: TokenCounter = count_tokens,
) -> TrimResult:
    """Keep the most recent turns that fit in ``budget`` tokens.

    Walks from newest to oldest. Each turn is first capped at ``per_turn_cap`` tokens
    (long assistant reports keep their opening section), then added while the running
    total stays within ``budget``. The first turn that does not fit, and every older
    one, is dropped. The newest turn is always kept (truncated if necessary) as long as
    the budget is positive. Returns turns in chronological order.
    """
    result = TrimResult()
    if budget <= 0 or not turns:
        result.dropped = len(turns)
        return result

    cap = min(per_turn_cap, budget)
    kept_reversed: List[Turn] = []
    total = 0

    for index in range(len(turns) - 1, -1, -1):
        turn = turns[index]
        label_tokens = count(role_label(turn["role"]))
        content = truncate_to_tokens(turn["content"], cap - label_tokens, count)
        cost = count(format_turn({"role": turn["role"], "content": content}))
        if total + cost > budget:
            result.dropped = index + 1
            break
        total += cost
        kept_reversed.append({"role": turn["role"], "content": content})
        result.truncated += int(content != turn["content"])

    result.turns = list(reversed(kept_reversed))
    result.tokens = total
    return result


def build_history_prompt(trimmed: TrimResult) -> str:
    """Render trimmed turns as a prompt block ('' when there is nothing to add)."""
    if not trimmed.turns:
        return ""
    lines = "\n".join(format_turn(turn) for turn in trimmed.turns)
    return (
        "\n\nPrevious conversation (oldest first). Use it only to resolve references "
        "such as 'it', 'that company' or 'compare with the previous topic':\n" + lines
    )


class SessionStore:
    """SQLite-backed conversation turns, keyed by session id."""

    def __init__(self, db_path: str = "./research_history.db", max_turns: int = MAX_STORED_TURNS):
        self.db_path = db_path
        self.max_turns = max_turns
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turns (session_id, id)"
            )

    def _connect(self) -> sqlite3.Connection:
        # One short-lived connection per operation keeps this safe across the request
        # threads and the background research thread.
        return sqlite3.connect(self.db_path, timeout=10)

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        validate_session_id(session_id)
        if role not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversation_turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            # Keep only the newest ``max_turns`` rows so a session cannot grow forever.
            conn.execute(
                """
                DELETE FROM conversation_turns
                WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM conversation_turns WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                )
                """,
                (session_id, session_id, self.max_turns),
            )

    def get_turns(self, session_id: str) -> List[Turn]:
        validate_session_id(session_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM conversation_turns WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [{"role": r[0], "content": r[1], "created_at": r[2]} for r in rows]

    def clear(self, session_id: str) -> int:
        validate_session_id(session_id)
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversation_turns WHERE session_id = ?", (session_id,)
            )
            return cursor.rowcount
