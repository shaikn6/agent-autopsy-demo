from datetime import datetime

from autopsy.patterns import FailurePattern
from autopsy.report import build_report

XSS = "<script>alert(1)</script>"
IMG = '<img src=x onerror="alert(2)">'


def _html(agent_name=XSS, tool=IMG, summary=None):
    pattern = FailurePattern(
        name=tool,
        severity="HIGH",
        description=f"called {tool}",
        step_ids=[tool],
        recommendation=f"remove {tool}",
    )
    now = datetime(2026, 1, 1)
    graph = {
        "nodes": [{"id": tool, "type": "TOOL_CALL", "tokens_used": 5, "timestamp": "t"}],
        "edges": [],
    }
    report = build_report(
        agent_name=agent_name,
        started_at=now,
        completed_at=now,
        status="FAILED",
        graph_dict=graph,
        failure_patterns=[pattern],
        total_tokens=5,
        total_latency_ms=1.0,
    )
    if summary is not None:
        report.summary = summary
    return report.to_html()


def test_agent_name_tool_names_and_summary_are_escaped():
    out = _html(summary=f"bad {XSS}")
    assert "<script>" not in out
    assert "<img" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out
    assert "&lt;img src=x onerror=" in out
    # title, heading, pattern name, step list, graph row and summary all escaped
    assert out.count("&lt;script&gt;") >= 3


def test_safe_inputs_render_unchanged():
    out = _html(agent_name="demo", tool="search", summary="Agent 'demo' failed.")
    assert "<h1>Autopsy Report — demo</h1>" in out
    assert "<p>Agent 'demo' failed.</p>" in out
    assert "<code>search</code>" in out
