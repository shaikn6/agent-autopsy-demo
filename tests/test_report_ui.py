import re

import gradio as gr

import app
import evaluation_tables
from examples_traces import EXAMPLES


def test_post_mortem_numbers_affected_steps_by_trace_position():
    trace = EXAMPLES["Infinite loop + error cascade"]
    report = app.replay_trace(trace)
    node_types = {
        node["id"]: node["type"]
        for node in report.graph["nodes"]
        if node["type"] not in ("START", "END")
    }
    markdown = app._post_mortem_markdown(report)
    affected_lines = re.findall(r"^\*\*Affected steps:\*\* (.+)$", markdown, re.MULTILINE)
    expected_ids = {
        step_id for pattern in report.failure_patterns for step_id in pattern.step_ids
        if step_id in node_types
    }
    assert expected_ids
    numbered_ids = set()
    for line in affected_lines:
        for number, step_id in re.findall(r"step (\d+) \(`([^`]+)`\)", line):
            index = int(number)
            assert list(node_types)[index] == step_id
            assert trace["steps"][index]["type"].upper() == node_types[step_id]
            numbered_ids.add(step_id)
    assert numbered_ids == expected_ids


def test_trace_schema_lists_call_fields():
    hints = [
        block.value for block in app.demo.blocks.values()
        if isinstance(block, gr.Markdown) and (block.value or "").startswith("**Trace schema:**")
    ]
    assert len(hints) == 1
    assert all(field in hints[0] for field in ("tool_name", "args", "result"))


def test_evaluation_summary_is_above_the_accordion():
    summary = evaluation_tables.render_all()["summary"]
    summaries = [
        block for block in app.demo.blocks.values()
        if isinstance(block, gr.Markdown) and block.value == summary
    ]
    assert len(summaries) == 1
    accordion = next(
        block for block in app.demo.children
        if isinstance(block, gr.Accordion) and block.label == "How well does it work on outside data?"
    )
    assert app.demo.children.index(summaries[0]) < app.demo.children.index(accordion)
