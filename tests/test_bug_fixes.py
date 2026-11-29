"""Regression tests for prompt, recovery, and embedding-cache handling."""
import pytest

from autopsy import AgentTracer, patterns


@pytest.mark.parametrize("prompt", ["", "   ", "same prompt"])
def test_only_non_empty_prompts_count_as_repeated(prompt, monkeypatch):
    monkeypatch.setattr(patterns, "_get_embedder", lambda: None)
    with AgentTracer(name="prompts") as tracer:
        for _ in range(3):
            tracer.record_llm_call(model="m", prompt=prompt, response="r", latency_ms=0, tokens=0)

    names = [pattern.name for pattern in tracer.get_report().failure_patterns]
    assert ("INFINITE_LOOP" in names) == bool(prompt.strip())
    assert "GOAL_DRIFT" not in names


def test_goal_drift_uses_first_and_last_two_non_empty_prompts(monkeypatch):
    monkeypatch.setattr(patterns, "_get_embedder", lambda: None)
    with AgentTracer(name="drift") as tracer:
        ids = [
            tracer.record_llm_call(model="m", prompt=prompt, response="r", latency_ms=0, tokens=0)
            for prompt in (" ", "  weather forecast  ", "bake bread", "", "repair bicycle", " ")
        ]

    drift, = [p for p in tracer.get_report().failure_patterns if p.name == "GOAL_DRIFT"]
    assert drift.step_ids == [ids[1], ids[2], ids[4]]


@pytest.mark.parametrize("result, unrecovered", [
    ({"error": "Timeout"}, True),
    ("Error: 503", True),
    ("  Exception: timeout", True),
    ("Traceback (most recent call last):", True),
    (None, False),  # a missing result is not evidence of failure
    ({"temp": 12}, False),
])
def test_error_followed_by_an_error_result_is_not_recovered(result, unrecovered):
    with AgentTracer(name="retry") as tracer:
        error_id = tracer.record_error(Exception("Timeout"))
        tracer.record_tool_call(tool_name="api", args={}, result=result, latency_ms=0)

    errors = [p for p in tracer.get_report().failure_patterns if p.name == "UNRECOVERED_ERROR"]
    assert [p.step_ids for p in errors] == ([[error_id]] if unrecovered else [])


def test_embedding_cache_evicts_least_recently_used_text(monkeypatch):
    class FakeEmbedder:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(patterns, "_get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(patterns, "_EMBED_CACHE_MAX", 3)
    patterns._embed_cache.clear()
    try:
        for i in range(9):
            assert patterns._embed_unit(str(i)) == (1.0, 0.0)
            assert len(patterns._embed_cache) <= 3

        patterns._embed_unit("6")
        patterns._embed_unit("9")
        assert list(patterns._embed_cache) == ["8", "6", "9"]
    finally:
        patterns._embed_cache.clear()
