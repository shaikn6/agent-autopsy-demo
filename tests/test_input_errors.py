"""Bad traces must fail with a message that names the problem."""
import json

import gradio as gr
import pytest

import app


def test_empty_trace_is_rejected_not_reported_as_success():
    with pytest.raises(ValueError, match="no steps"):
        app.replay_trace({"name": "x", "steps": []})


def test_non_numeric_latency_names_the_field():
    steps = [{"type": "LLM_CALL", "prompt": "p", "response": "r", "latency_ms": "x"}]
    with pytest.raises(ValueError, match="Step 0: `latency_ms` must be a number"):
        app.replay_trace({"name": "x", "steps": steps})


OVERFLOWING_TOKENS = '{"name":"x","steps":[{"type":"LLM_CALL","prompt":"p","tokens":1e400}]}'


@pytest.mark.parametrize("field, value", [
    ("tokens", "1e400"),
    ("latency_ms", "NaN"),
    ("context_window", "Infinity"),
    ("tokens", "-Infinity"),
])
def test_non_finite_values_name_the_field(field, value):
    trace = json.loads(OVERFLOWING_TOKENS.replace('"tokens":1e400', f'"{field}":{value}'))
    with pytest.raises(ValueError, match=f"Step 0: `{field}` must be a finite number"):
        app.replay_trace(trace)


@pytest.mark.parametrize("field", ["latency_ms", "tokens", "context_window"])
def test_negative_values_name_the_field(field):
    steps = [{"type": "LLM_CALL", "prompt": "p", field: -1}]
    with pytest.raises(ValueError, match=f"Step 0: `{field}` must be a non-negative number"):
        app.replay_trace({"name": "x", "steps": steps})


def test_analyze_reports_overflowing_tokens_as_input_error():
    with pytest.raises(gr.Error, match="Step 0: `tokens` must be a finite number"):
        app.analyze(OVERFLOWING_TOKENS)
