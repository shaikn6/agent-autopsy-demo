from autopsy.tracer import AgentTracer


def test_total_steps_excludes_start_and_end():
    with AgentTracer(name="test-agent") as tracer:
        tracer.record_llm_call("model", "prompt", "response", 1, 10)
        tracer.record_tool_call("tool_one", {}, "result", 1)
        tracer.record_tool_call("tool_two", {}, "result", 1)

    assert tracer.get_report().total_steps == 3
