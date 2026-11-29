import json

import pytest

import app
from eval import convert


def ag2_messages():
    return [("user", "Find the answer"),
            ("assistant", "Run this code"),
            ("Computer_terminal", "exitcode: 1 (execution failed)\nbad code"),
            ("Computer_terminal", "There is no code from the last message")]


def handcrafted_messages():
    return [("human", "Find a page"),
            ("Orchestrator (thought)", "Next speaker WebSurfer"),
            ("Orchestrator (-> WebSurfer)", "Open the page"),
            ("WebSurfer", "Web surfing error: unavailable\nTry later"),
            ("Orchestrator (termination condition)", "Stop")]


def mad_messages():
    return list(convert._mad_messages(
        "preamble to discard\n---------- user ----------\nFind a file\n"
        "---------- assistant ----------\nRun a command\n"
        "---------- ComputerTerminal ----------\nNo code blocks found in the thread\n"
        "---------- ComputerTerminal ----------\nexit code: 2\nfailed\n"
        "---------- assistant ----------\nTry again\nSCENARIO.PY COMPLETE !#!#\n"))


@pytest.mark.parametrize("messages,ag2,types", [
    (ag2_messages(), True, ["DECISION", "LLM_CALL", "TOOL_CALL", "ERROR"]),
    (handcrafted_messages(), False,
     ["DECISION", "LLM_CALL", "TOOL_CALL", "ERROR", "DECISION"]),
    (mad_messages(), False,
     ["DECISION", "LLM_CALL", "TOOL_CALL", "ERROR", "LLM_CALL"]),
])
def test_frozen_mapping(messages, ag2, types):
    steps = convert._steps(messages, ag2)
    assert [s["type"] for s in steps] == types
    kept = [m for m in messages if not m[1].startswith((
        "There is no code from the last", "Next speaker ",
        "No code blocks found in the thread"))]
    assert steps[1]["prompt"] == f"[{kept[0][0]}] {kept[0][1]}"
    assert steps[2]["args"] == {"request": kept[1][1]}
    assert steps[3]["error"] == kept[2][1].splitlines()[0]
    if steps[-1]["type"] == "LLM_CALL":
        assert steps[-1]["prompt"] == "\n".join(f"[{s}] {c}" for s, c in kept[:-1])
        assert steps[-1]["response"] == "Try again"
    for step in steps:
        assert not {"tokens", "context_window", "latency_ms"} & step.keys()
    assert app.replay_trace({"name": "fixture", "steps": steps}) is not None


def test_mad_discards_runner_and_preamble():
    messages = mad_messages()
    assert messages[0] == ("user", "Find a file")
    assert messages[-1] == ("assistant", "Try again")


def test_mad_deduplicates_trajectories(tmp_path):
    kept = dict.fromkeys(convert.CODES, 0)
    dropped = {**kept, "1.3": 1}
    rows = [
        {"mas_name": "Magentic", "trace_id": 1,
         "trace": {"key": key, "trajectory": trajectory}, "mast_annotation": mast}
        for key, trajectory, mast in [
            ("Magentic_One_GPT4o", "---------- user ----------\nFirst", kept),
            ("MagenticOne_GAIA_GPT4o", "---------- user ----------\nFirst", dropped),
            ("Magentic_One_GPT4o", "---------- user ----------\nSecond", kept)]]
    path = tmp_path / "mad.json"
    path.write_text(json.dumps(rows))
    traces = list(convert.mad_magentic_traces(path))
    assert len(traces) == len({trace["id"] for trace in traces}) == 2
    assert traces[0]["labels"]["mast"] == kept
    assert [trace["trace"]["steps"][0]["description"] for trace in traces] == [
        "Goal: First", "Goal: Second"]
    assert convert.mad_magentic_duplicates(path) == [(kept, dropped)]


def test_wilson_zero():
    from eval.run_eval import wilson

    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=0.0001)
    assert wilson(0, 0) == [0, 1]


def test_loop_ablation_preserves_prompt_and_other_findings():
    from eval.run_eval import flagged

    assert not flagged({"patterns": ["INFINITE_LOOP"], "loop_rules": ["tool_name"]}, True)
    assert flagged({"patterns": ["INFINITE_LOOP"], "loop_rules": ["tool_name", "prompt"]}, True)
    assert flagged({"patterns": ["INFINITE_LOOP", "GOAL_DRIFT"], "loop_rules": ["tool_name"]}, True)


def test_mad_agreement_and_discrimination_handle_nulls():
    from eval.run_eval import mad_metrics

    def row(code, clean, has_null, patterns):
        return {"patterns": patterns, "loop_rules": [],
                "labels": {"mast": {"1.3": code, "2.3": None},
                           "clean": clean, "has_null": has_null}}

    result = mad_metrics([row(1, False, False, ["REDUNDANT_TOOL_CALL"]),
                          row(0, True, False, []),
                          row(0, False, True, ["GOAL_DRIFT"]),
                          row(None, False, True, [])])
    agreement = result["agreement"]["1.3_step_repetition"]
    assert [agreement[k] for k in ("TP", "FP", "FN", "TN")] == [1, 0, 0, 2]
    assert result["agreement"]["2.3_task_derailment"]["sensitivity"] == {
        "k": 0, "n": 0, "rate": None, "ci95": [0, 1]}
    rates = result["discrimination"]["flag_rate"]
    assert rates["recall"]["n"] == rates["false_alarm"]["n"] == 1
    assert rates["recall_minus_false_alarm"] == {"rate": 1.0, "ci95": [1.0, 1.0]}


def test_length_baseline():
    from eval.run_eval import length_baseline

    def row(n, clean, has_null=False):
        return {"n_steps": n, "labels": {"clean": clean, "has_null": has_null},
                "patterns": [], "current_patterns": [], "loop_rules": []}

    dev = [row(2, True), row(8, False), row(99, False, True)]
    test = [row(2, False), row(8, True)]
    result = length_baseline(dev, test)
    assert result["threshold"] == 2
    assert result["recall"]["rate"] == 0
    assert result["false_alarm"]["rate"] == 1
    assert result["recall_minus_false_alarm"]["rate"] == -1
    # No engine pattern fires on these rows, so the engine is 1 point better than the inverted baseline.
    assert result["engine_minus_baseline"]["current_engine"]["rate"] == 1
    assert length_baseline([], test)["threshold"] is None
