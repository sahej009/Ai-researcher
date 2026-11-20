import importlib
import json
import sys
from unittest.mock import MagicMock

import pytest

from conversation_memory import (
    SessionStore,
    TRUNCATION_MARKER,
    build_history_prompt,
    trim_history,
    truncate_to_tokens,
    validate_session_id,
)


def words(text: str) -> int:
    """Deterministic token counter for tests: one token per whitespace-separated word."""
    return len(text.split())


def turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# ---------- token-budgeted trimming ----------


def test_trim_keeps_everything_when_it_fits():
    turns = [turn("user", "tesla earnings"), turn("assistant", "revenue grew")]
    result = trim_history(turns, budget=100, per_turn_cap=50, count=words)
    assert result.turns == turns
    assert result.dropped == 0 and result.truncated == 0


def test_trim_drops_oldest_turns_first_and_keeps_chronological_order():
    turns = [turn("user", f"topic number {i}") for i in range(6)]  # 4 tokens each incl. "User:"
    result = trim_history(turns, budget=11, per_turn_cap=50, count=words)  # fits 2 turns (8), not 3 (12)
    assert [t["content"] for t in result.turns] == ["topic number 4", "topic number 5"]
    assert result.dropped == 4
    assert result.tokens == 8


def test_trim_never_exceeds_budget():
    turns = [turn("assistant", "word " * 40) for _ in range(10)]
    for budget in (5, 20, 60, 200):
        result = trim_history(turns, budget=budget, per_turn_cap=30, count=words)
        assert result.tokens <= budget


def test_long_turn_is_capped_and_marked():
    long_report = "finding " * 500
    result = trim_history(
        [turn("assistant", long_report)], budget=1000, per_turn_cap=40, count=words
    )
    kept = result.turns[0]["content"]
    assert kept.endswith(TRUNCATION_MARKER.strip()) or TRUNCATION_MARKER in kept
    assert result.truncated == 1
    assert words("Assistant: " + kept) <= 40


def test_newest_turn_is_kept_even_if_larger_than_budget():
    result = trim_history(
        [turn("user", "old"), turn("assistant", "x " * 200)],
        budget=15,
        per_turn_cap=500,
        count=words,
    )
    assert len(result.turns) == 1 and result.turns[0]["role"] == "assistant"
    assert result.tokens <= 15


def test_zero_budget_or_empty_history_returns_nothing():
    assert trim_history([turn("user", "hi")], budget=0, count=words).turns == []
    assert trim_history([], budget=100, count=words).turns == []


def test_truncate_to_tokens_fits_limit():
    text = " ".join(str(i) for i in range(200))
    cut = truncate_to_tokens(text, 25, words)
    assert words(cut) <= 25 and cut.endswith("[truncated]")
    assert truncate_to_tokens("short text", 25, words) == "short text"


def test_prompt_block_empty_without_history_and_ordered_with_it():
    assert build_history_prompt(trim_history([], count=words)) == ""
    prompt = build_history_prompt(
        trim_history([turn("user", "tesla"), turn("assistant", "report")], count=words)
    )
    assert prompt.index("User: tesla") < prompt.index("Assistant: report")


# ---------- session store ----------


@pytest.fixture
def store(tmp_path):
    return SessionStore(db_path=str(tmp_path / "mem.db"), max_turns=6)


def test_store_roundtrip_in_order(store):
    store.add_turn("s1", "user", "first")
    store.add_turn("s1", "assistant", "answer")
    turns = store.get_turns("s1")
    assert [(t["role"], t["content"]) for t in turns] == [("user", "first"), ("assistant", "answer")]


def test_sessions_are_isolated_and_clearable(store):
    store.add_turn("a", "user", "for a")
    store.add_turn("b", "user", "for b")
    assert [t["content"] for t in store.get_turns("a")] == ["for a"]
    assert store.clear("a") == 1
    assert store.get_turns("a") == []
    assert len(store.get_turns("b")) == 1


def test_store_prunes_to_newest_turns(store):
    for i in range(10):
        store.add_turn("s", "user", f"turn {i}")
    contents = [t["content"] for t in store.get_turns("s")]
    assert contents == [f"turn {i}" for i in range(4, 10)]


def test_validation_rejects_bad_ids_and_roles(store):
    for bad in ("", "has space", "../etc", "x" * 65, "semi;colon"):
        with pytest.raises(ValueError):
            validate_session_id(bad)
    with pytest.raises(ValueError):
        store.add_turn("ok", "system", "nope")


# ---------- endpoint wiring (heavy AI libraries stubbed out) ----------

HEAVY_MODULES = [
    "crewai",
    "crewai.tools",
    "llama_index",
    "llama_index.core",
    "llama_index.vector_stores",
    "llama_index.vector_stores.qdrant",
    "llama_index.embeddings",
    "llama_index.embeddings.cohere",
    "llama_index.readers",
    "llama_index.readers.file",
    "llama_index.postprocessor",
    "llama_index.postprocessor.cohere_rerank",
    "llama_index.llms",
    "llama_index.llms.groq",
    "qdrant_client",
]


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    stubs = {name: MagicMock() for name in HEAVY_MODULES}
    stubs["crewai"].Crew.return_value.kickoff.return_value = "FINAL REPORT ABOUT TESLA"
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setenv("COHERE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    main.models_loaded = False
    yield TestClient(main.app), stubs["crewai"], main
    sys.modules.pop("main", None)


def events(response):
    return [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def test_follow_up_prompt_contains_previous_turns_and_turns_are_saved(app_client):
    client, crewai, main = app_client

    first = client.get("/api/research", params={"topic": "Tesla Q3 earnings", "session_id": "sess-1"})
    assert events(first)[-1]["type"] == "complete"
    first_desc = crewai.Task.call_args_list[0].kwargs["description"]
    assert "Previous conversation" not in first_desc  # nothing to remember yet

    second = client.get("/api/research", params={"topic": "compare it with BYD", "session_id": "sess-1"})
    logs = [e["message"] for e in events(second) if e["type"] == "log"]
    assert any(m.startswith("Memory: using 2 of 2 prior turns") for m in logs)
    second_desc = crewai.Task.call_args_list[3].kwargs["description"]  # 3 tasks per crew run
    assert "User: Tesla Q3 earnings" in second_desc
    assert "FINAL REPORT ABOUT TESLA" in second_desc
    assert "compare it with BYD" in second_desc

    saved = client.get("/api/sessions/sess-1").json()["turns"]
    assert [t["role"] for t in saved] == ["user", "assistant", "user", "assistant"]


def test_requests_without_session_id_stay_stateless(app_client):
    client, crewai, main = app_client
    client.get("/api/research", params={"topic": "anything"})
    desc = crewai.Task.call_args_list[0].kwargs["description"]
    assert "Previous conversation" not in desc
    assert main.memory_store.get_turns("sess-x") == []


def test_reset_and_validation_endpoints(app_client):
    client, _, main = app_client
    main.memory_store.add_turn("keep", "user", "hello")
    assert client.delete("/api/sessions/keep").json() == {"session_id": "keep", "deleted": 1}
    assert client.get("/api/sessions/keep").json()["turns"] == []
    assert client.get("/api/sessions/bad id!").status_code in (400, 404)
    assert client.get("/api/research", params={"topic": "t", "session_id": "bad id!"}).status_code == 400
