import json
from pathlib import Path

import evaluation_tables


ROOT = Path(__file__).resolve().parents[1]


def _block(name):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    return readme.split(f"<!-- table:{name} -->")[1].split(f"<!-- /table:{name} -->")[0]


def _result(filename):
    return json.loads((ROOT / "eval" / filename).read_text(encoding="utf-8"))


def _engine_row(name, prefix):
    row = next(line for line in _block(name).splitlines() if line.startswith(prefix))
    return row.split("|")[1:-1]


def test_readme_blocks_match_generated_tables():
    for name, markdown in evaluation_tables.render_all(ROOT).items():
        assert _block(name) == f"\n{markdown}\n", name


def test_attribution_pooled_engine_step_count_comes_from_results():
    pooled = _result("attribution_results.json")["test"]["pooled"]
    step = pooled["engine"]["step"]
    row = _engine_row("attribution", "| Engine (rule ")
    assert f"({step['k']}/{step['n']})" in row[-1]


def test_fresh_engine_counts_come_from_results():
    test = _result("fresh_results.json")["test"]
    recall = test["AG2"]["methods"]["engine"]["recall"]
    false_alarm = test["pooled"]["methods"]["engine"]["false_alarm"]
    ag2 = _engine_row("fresh", "| AG2 | Engine (any pattern) |")
    pooled = _engine_row("fresh", "| Pooled (mixes frameworks) | Engine (any pattern) |")
    assert f"({recall['k']}/{recall['n']})" in ag2[2]
    assert f"({false_alarm['k']}/{false_alarm['n']})" in pooled[3]


def test_summary_pooled_step_interval_comes_from_results():
    pooled = _result("attribution_results.json")["test"]["pooled"]
    step = pooled["engine_minus_positional"]["step"]
    lo, hi = step["ci95"]
    assert f"{step['rate'] * 100:+.1f} pts [{lo * 100:.1f}, {hi * 100:.1f}]" in _block("summary")


def test_verdict_follows_interval():
    for interval, expected in (
        ([-0.1, 0.1], "no better than"),
        ([0.1, 0.2], "better than"),
        ([-0.2, -0.1], "worse than"),
        ([0, 0], "no better than"),
    ):
        assert evaluation_tables._verdict({"ci95": interval}) == expected
