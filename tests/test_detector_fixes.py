"""Regression tests for the detector fixes (Batch A: crash/robustness; Batch B: semantics)."""

import pytest

import autopsy.patterns as P
from autopsy.patterns import FailurePatternDetector
from autopsy.graph import ExecutionGraph, StepType


@pytest.fixture(autouse=True)
def _no_embedder(monkeypatch):
    # Deterministic, model-free goal-drift for these synthetic graphs. Scoped to this
    # module and auto-reverted, so it never leaks into the embedding-dependent suite.
    monkeypatch.setattr(P, "_get_embedder", lambda: None)


def _names(graph):
    return [p.name for p in FailurePatternDetector().detect(graph)]


# ---- Batch A: number-neutral robustness ----------------------------------

def test_mixed_type_arg_keys_do_not_crash():
    g = ExecutionGraph()
    for _ in range(2):
        g.add_step(StepType.TOOL_CALL, {"tool_name": "t", "args": {1: "a", "b": 2}, "result": "ok"})
    _names(g)  # must not raise


def test_none_tokens_used_does_not_crash():
    g = ExecutionGraph()
    g.add_step(StepType.LLM_CALL, {"prompt": "hi", "context_window": 128000}, tokens_used=None)
    _names(g)  # must not raise


def test_bow_identical_prompts_score_one():
    assert P._cosine_similarity_bow('{"task":"A"}', '{"task":"A"}') == 1.0
    assert P._cosine_similarity_bow("Q3 revenue", "Q3 earnings") > 0.0


# ---- Batch B: semantic fixes ----------------------------------------------

def test_empty_tool_loop_reports_one_finding_per_run_with_true_count():
    g = ExecutionGraph()
    for i in range(5):
        g.add_step(StepType.TOOL_CALL, {"tool_name": "srch", "args": {"q": i}, "result": None})
    loops = [p for p in FailurePatternDetector().detect(g) if p.name == "EMPTY_TOOL_LOOP"]
    assert len(loops) == 1
    assert len(loops[0].step_ids) == 5


def test_cost_runaway_not_masked_by_earlier_token_explosion():
    g = ExecutionGraph()
    for t in [120000, 1000, 60000, 80000, 100000]:
        g.add_step(StepType.LLM_CALL, {"prompt": f"p{t}", "context_window": 128000}, tokens_used=t)
    names = _names(g)
    assert "TOKEN_EXPLOSION" in names
    assert "COST_RUNAWAY" in names


def test_unrecovered_error_after_a_recovered_cascade_is_reported():
    g = ExecutionGraph()
    for _ in range(3):
        g.add_step("ERROR", {"error": "boom"})
    g.add_step(StepType.TOOL_CALL, {"tool_name": "t", "args": {}, "result": "ok"})  # recovers the cascade
    g.add_step(StepType.LLM_CALL, {"prompt": "next"})
    g.add_step("ERROR", {"error": "final"})  # new, unrecovered
    names = _names(g)
    assert "ERROR_CASCADE" in names
    assert "UNRECOVERED_ERROR" in names
