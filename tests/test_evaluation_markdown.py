from evaluation_tables import magentic


def test_evaluation_markdown_compares_both_engines_to_the_baseline():
    difference = {"rate": 0.5, "ci95": [0.3, 0.7]}
    row = {
        "recall": {"rate": 0.75, "ci95": [0.3, 0.95], "k": 3, "n": 4},
        "false_alarm": {"rate": 0.25, "ci95": [0.05, 0.7], "k": 1, "n": 4},
        "recall_minus_false_alarm": difference,
    }
    mad = {
        "discrimination": {"flag_rate": row, "current_engine": row},
        "length_baseline": {
            **row,
            "threshold": 12,
            "engine_minus_baseline": {
                "flag_rate": {"rate": 0, "ci95": [-0.1, 0.1]},
                "current_engine": {"rate": 0, "ci95": [0, 0]},
            },
        },
    }
    results = {"metrics": {"test": {"all": {"mad": mad}}}}

    markdown = magentic({"magentic": results})
    assert markdown.startswith(
        "Magentic-One test half of MAD (tuned: it shaped the current loop rule): 4 failed, 4 clean."
    )
    assert "Engine, previous loop rule (any tool name 3+ times)" in markdown
    assert "Engine, current loop rule (same args or same result 3+ times)" in markdown
    assert "Step-count baseline (more than 12 steps, cut-off fit on the dev half)" in markdown
    assert "The interval includes 0, so it does not beat the step-count baseline." in markdown
