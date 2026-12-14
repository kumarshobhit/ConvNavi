import json

import pandas as pd

from memory import kv_store


def test_memory_add_preserves_cuisine_alternatives_per_user(tmp_path):
    memory_path = tmp_path / "kv_memory.csv"

    first = kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=memory_path)
    second = kv_store.memory_add(1, "User_cuisine_preference", "Japanese", memory_path=memory_path)
    other_user = kv_store.memory_add(2, "User_cuisine_preference", "Mexican", memory_path=memory_path)

    rows = pd.read_csv(memory_path, dtype=str).fillna("")

    assert first["value"] == "Italian"
    assert second["value"] == "Italian, Japanese"
    assert other_user["value"] == "Mexican"
    assert len(rows) == 2
    assert rows[rows["user_id"] == "1"].iloc[0]["value"] == "Italian, Japanese"
    assert rows[rows["user_id"] == "2"].iloc[0]["value"] == "Mexican"


def test_memory_add_preserves_different_conditions(tmp_path):
    memory_path = tmp_path / "kv_memory.csv"

    kv_store.memory_add(1, "User_noise_level_preference", "quiet", condition="with_family", memory_path=memory_path)
    kv_store.memory_add(1, "User_noise_level_preference", "lively", condition="with_friends", memory_path=memory_path)
    kv_store.memory_add(1, "User_noise_level_preference", "silent", condition="with_family", memory_path=memory_path)

    rows = kv_store.memory_search(1, "User_noise_level_preference", memory_path=memory_path)

    assert len(rows) == 2
    assert {row["condition"] for row in rows} == {"with_family", "with_friends"}
    assert {row["value"] for row in rows} == {"silent", "lively"}


def test_memory_add_truncates_value_to_50_chars(tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    long_value = "x" * 80

    kv_store.memory_add(1, "User_route_avoid", long_value, memory_path=memory_path)

    rows = kv_store.memory_list(1, memory_path=memory_path)
    assert rows[0]["value"] == "x" * 50


def test_memory_remove_and_search(tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=memory_path)
    kv_store.memory_add(1, "User_price_preference", "cheap", memory_path=memory_path)

    assert kv_store.memory_search(1, "User_cuisine_preference", memory_path=memory_path)[0]["value"] == "Italian"
    assert kv_store.memory_search(1, "price", memory_path=memory_path)[0]["value"] == "cheap"
    assert kv_store.memory_remove(1, "User_price_preference", memory_path=memory_path) == 1
    assert kv_store.memory_search(1, "price", memory_path=memory_path) == []


def test_retrieve_filters_conditional_preferences(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    kv_store.memory_add(1, "User_noise_level_preference", "quiet", condition="with_family", memory_path=memory_path)

    def fake_pass_llm(**kwargs):
        return (
            '[{"tool": "memory_search", "arguments": {"key": "User_noise_level_preference"}}]',
            10,
            5,
        )

    monkeypatch.setattr("llm.llm_selector.pass_llm", fake_pass_llm)

    no_condition = kv_store.retrieve_from_kv_store(1, "Find a restaurant", memory_path=memory_path)
    with_condition = kv_store.retrieve_from_kv_store(1, "Find a restaurant for my kids", memory_path=memory_path)

    assert no_condition["entries"] == []
    assert with_condition["entries"][0]["value"] == "quiet"


def test_save_to_kv_store_executes_mocked_tool_calls(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"

    def fake_pass_llm(**kwargs):
        return (
            """
            [
              {"tool": "memory_search", "arguments": {"key": "User_cuisine_preference"}},
              {"tool": "memory_add", "arguments": {"key": "User_cuisine_preference", "value": "Italian", "condition": ""}}
            ]
            """,
            11,
            7,
        )

    monkeypatch.setattr("llm.llm_selector.pass_llm", fake_pass_llm)

    result = kv_store.save_to_kv_store(1, '[{"question": "Italian please"}]', session_id="s1", memory_path=memory_path)

    rows = kv_store.memory_list(1, memory_path=memory_path)
    assert [entry["tool"] for entry in result["executed"]] == ["memory_search", "memory_add"]
    assert "raw_response" in result
    assert rows[0]["key"] == "User_cuisine_preference"
    assert rows[0]["value"] == "Italian"
    assert rows[0]["session_id"] == "s1"


def test_retrieve_formats_context(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=memory_path)
    kv_store.memory_add(1, "User_price_preference", "cheap", memory_path=memory_path)

    def fake_pass_llm(**kwargs):
        return (
            """
            [
              {"tool": "memory_search", "arguments": {"key": "User_cuisine_preference"}},
              {"tool": "memory_search", "arguments": {"key": "User_price_preference"}}
            ]
            """,
            12,
            6,
        )

    monkeypatch.setattr("llm.llm_selector.pass_llm", fake_pass_llm)

    result = kv_store.retrieve_from_kv_store(1, "Find dinner", memory_path=memory_path)

    assert "- cuisine: Italian" in result["context"]
    assert "- price: cheap" in result["context"]


def test_coreference_includes_latest_episodic_memory(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    episodic_path = tmp_path / "navigation_memory.csv"
    pd.DataFrame(
        [
            {"time": "2026-01-01T00:00:00Z", "conversation_id": "old", "summary": "Old destination."},
            {"time": "2026-01-02T00:00:00Z", "conversation_id": "new", "summary": "Went to Barbuzzo."},
        ]
    ).to_csv(episodic_path, index=False)

    def fake_pass_llm(**kwargs):
        return ("[]", 3, 2)

    monkeypatch.setattr("llm.llm_selector.pass_llm", fake_pass_llm)

    result = kv_store.retrieve_from_kv_store(
        1,
        "Find another one like last time",
        memory_path=memory_path,
        episodic_memory_path=episodic_path,
    )

    assert result["episodic_memory"]["summary"] == "Went to Barbuzzo."
    assert "Went to Barbuzzo." in result["context"]


def test_kv_only_coreference_excludes_episodic_memory(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    episodic_path = tmp_path / "navigation_memory.csv"
    pd.DataFrame(
        [{"time": "2026-01-02T00:00:00Z", "conversation_id": "old", "summary": "Old destination."}]
    ).to_csv(episodic_path, index=False)

    monkeypatch.setattr("llm.llm_selector.pass_llm", lambda **kwargs: ("[]", 3, 2))

    result = kv_store.retrieve_from_kv_store(
        1,
        "Find another one like last time",
        memory_path=memory_path,
        episodic_memory_path=episodic_path,
        include_episodic_memory=False,
    )

    assert result["episodic_memory"] is None
    assert "Old destination." not in result["context"]


def test_replace_kv_memory_converts_rag_rows(monkeypatch, tmp_path):
    memory_path = tmp_path / "kv_memory.csv"
    kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=memory_path)

    monkeypatch.setattr(
        "llm.llm_selector.pass_llm",
        lambda **kwargs: (
            '[{"tool": "memory_add", "arguments": {"key": "User_price_preference", "value": "cheap"}}]',
            4,
            2,
        ),
    )

    result = kv_store.replace_kv_memory(
        1,
        [{"time": "2026-01-01T00:00:00Z", "conversation_id": "seed", "summary": "Driver prefers cheap food."}],
        memory_path=memory_path,
    )

    assert kv_store.memory_search(1, "User_cuisine_preference", memory_path=memory_path) == []
    assert kv_store.memory_search(1, "User_price_preference", memory_path=memory_path)[0]["value"] == "cheap"
    assert result["executed"][0]["row"]["session_id"] == "seed"


def test_holder_scoping_and_explicit_cuisine_correction(tmp_path):
    path = tmp_path / "kv.csv"
    kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=path)
    kv_store.memory_add(1, "User_cuisine_preference", ["Greek", "French"], holder="Omar", memory_path=path)
    assert kv_store.memory_search(1, "cuisine", memory_path=path)[0]["value"] == "Italian"
    assert kv_store.memory_search(1, "cuisine", holder="OMAR", memory_path=path)[0]["value"] == "Greek, French"
    kv_store.memory_remove(1, "User_cuisine_preference", holder="Omar", memory_path=path)
    kv_store.memory_add(1, "User_cuisine_preference", "Japanese", holder="Omar", memory_path=path)
    assert kv_store.memory_search(1, "cuisine", holder="Omar", memory_path=path)[0]["value"] == "Japanese"
    assert kv_store.memory_search(1, "cuisine", memory_path=path)[0]["value"] == "Italian"


def test_retrieval_keeps_holder_and_rejects_mixed_preferences(monkeypatch, tmp_path):
    path = tmp_path / "kv.csv"
    kv_store.memory_add(1, "User_cuisine_preference", "Italian", memory_path=path)
    kv_store.memory_add(1, "User_cuisine_preference", "Greek", holder="Omar", memory_path=path)
    monkeypatch.setattr("llm.llm_selector.pass_llm", lambda **kwargs: (
        '[{"tool":"memory_search","arguments":{"key":"User_cuisine_preference","holder":"Omar"}}]', 1, 1))
    result = kv_store.retrieve_from_kv_store(1, "Find a restaurant Omar would like", memory_path=path)
    assert [entry["value"] for entry in result["entries"]] == ["Greek"]
    assert "[omar] cuisine: Greek" in result["context"]
    assert result["raw_response"] and result["schema_version"] == "kv-v2"
    monkeypatch.setattr("llm.llm_selector.pass_llm", lambda **kwargs: (
        '[{"tool":"memory_search","arguments":{"key":"User_cuisine_preference","holder":"Omar"}},'
        '{"tool":"memory_search","arguments":{"key":"User_cuisine_preference","holder":"user"}}]', 1, 1))
    result = kv_store.retrieve_from_kv_store(1, "Find a restaurant Omar would like", memory_path=path)
    assert result["entries"] == []
    assert {item["reason"] for item in result["rejected"]} == {"mixed_preference_holders"}


def test_legacy_rows_default_to_driver_without_modifying_file(tmp_path):
    path = tmp_path / "legacy.csv"
    pd.DataFrame([{"user_id": "1", "key": "User_cuisine_preference", "value": "Italian"}]).to_csv(path, index=False)
    before = path.read_bytes()
    assert kv_store.memory_search(1, "cuisine", memory_path=path)[0]["holder"] == "user"
    assert path.read_bytes() == before


def test_injected_history_preserves_holder_through_tool_execution(monkeypatch, tmp_path):
    path = tmp_path / "kv.csv"
    additions = [
        ("user", "User_cuisine_preference", "Italian"),
        ("Leo", "Person_relationship", "Marco's friend"),
        ("Marco", "Person_relationship", "driver's brother"),
        ("Leo", "User_cuisine_preference", "Vietnamese"),
        ("Leo", "User_cuisine_preference", "French"),
    ]
    responses = iter([
        json.dumps([{"tool": "memory_add", "arguments": {"holder": holder, "key": key, "value": value}}
                    for holder, key, value in additions]),
        '[{"tool":"memory_search","arguments":{"key":"User_cuisine_preference","holder":"Leo"}}]',
    ])
    budgets = []

    def fake_pass_llm(**kwargs):
        budgets.append(kwargs["max_tokens"])
        return next(responses), 1, 1

    monkeypatch.setattr("llm.llm_selector.pass_llm", fake_pass_llm)
    kv_store.replace_kv_memory(1, [{"summary": "I like Italian food. My brother Marco's friend Leo likes Vietnamese and French food."}], memory_path=path)
    selected = kv_store.retrieve_from_kv_store(1, "Find a cafe my brother's friend would like", memory_path=path)
    assert selected["entries"][0]["holder"] == "leo"
    assert selected["entries"][0]["value"] == "Vietnamese, French"
    assert kv_store.memory_search(1, "cuisine", memory_path=path)[0]["value"] == "Italian"
    assert budgets == [4096, 350]
