"""Exercise tool storm and empty-result detection through trace replay."""
import pytest

import app


def tool_call(i, tool_name, result):
    return {"type": "TOOL_CALL", "tool_name": tool_name, "args": {"query": i}, "result": result}


def llm_call(i):
    return {"type": "LLM_CALL", "prompt": f"Check weather observations for station {i}."}


def replay(steps):
    return app.replay_trace({"name": "tools", "steps": steps})


def assert_pattern_steps(report, name, indices):
    pattern, = [p for p in report.failure_patterns if p.name == name]
    # The START node precedes the replayed steps.
    assert pattern.step_ids == [report.graph["nodes"][i + 1]["id"] for i in indices]


def test_dense_tool_storm():
    tools = [tool_call(i, f"tool_{i}", {"value": i}) for i in range(10)]
    report = replay([llm_call(0), *tools, llm_call(1)])
    assert_pattern_steps(report, "TOOL_STORM", range(1, 11))


def test_tool_storm_in_sliding_window():
    tools = [tool_call(i, f"tool_{i}", {"value": i}) for i in range(10)]
    # Six checkpoints force the sliding-window branch. Only the last five enclose all ten calls.
    steps = [llm_call(0), llm_call(1), *tools[:3], llm_call(2), *tools[3:6],
             llm_call(3), *tools[6:9], llm_call(4), tools[9], llm_call(5)]
    assert_pattern_steps(replay(steps), "TOOL_STORM", [2, 3, 4, 6, 7, 8, 10, 11, 12, 14])


def test_nine_interleaved_tool_calls_are_not_a_storm():
    steps = []
    for i in range(9):
        steps.extend([llm_call(i), tool_call(i, f"tool_{i}", {"value": i})])
    assert "TOOL_STORM" not in [p.name for p in replay(steps).failure_patterns]


def test_three_consecutive_empty_results_from_one_tool():
    # Repeated args could also trigger INFINITE_LOOP, so give each call a distinct query.
    steps = [tool_call(i, "weather", result) for i, result in enumerate([None, "", []])]
    assert_pattern_steps(replay(steps), "EMPTY_TOOL_LOOP", range(3))


@pytest.mark.parametrize("calls", [
    [("weather", None), ("weather", ""), ("weather", {"temp": 12}), ("weather", [])],
    [("weather", None), ("forecast", ""), ("weather", []), ("forecast", None),
     ("weather", ""), ("forecast", [])],
])
def test_empty_results_must_be_consecutive_for_the_same_tool(calls):
    steps = [tool_call(i, name, result) for i, (name, result) in enumerate(calls)]
    assert "EMPTY_TOOL_LOOP" not in [p.name for p in replay(steps).failure_patterns]
