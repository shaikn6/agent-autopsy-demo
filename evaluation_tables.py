"""Render evaluation results for the README and the app."""

import argparse
import json
from pathlib import Path


SUBSETS = ("Algorithm-Generated", "Hand-Crafted", "pooled")
FRAMEWORKS = ("AG2", "MetaGPT", "pooled")
ATTRIBUTION_COLUMNS = ["AG2 agent", "AG2 step", "Hand-crafted agent", "Hand-crafted step"]
DETECTION_COLUMNS = ["Method", "Recall", "False alarms", "Recall minus false alarms"]


def _count(value):
    return f"{value['k']}/{value['n']}"


def _interval(value):
    lo, hi = value["ci95"]
    return f"[{lo * 100:.1f}, {hi * 100:.1f}]"


def _cell(value):
    if value["rate"] is None:
        return "n/a"
    return f"{value['rate']:.1%} {_interval(value)} ({_count(value)})"


def _difference(value):
    if value["rate"] is None:
        return "n/a"
    return f"{value['rate'] * 100:+.1f} pts {_interval(value)}"


def _verdict(value):
    lo, hi = value["ci95"]
    if lo > 0:
        return "better than"
    if hi < 0:
        return "worse than"
    return "no better than"


def _comparison(value, baseline):
    if value["rate"] is None:
        return "the paired interval is unavailable"
    return f"the engine is {_verdict(value)} {baseline}"


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def _header(columns):
    return [_row(columns), "|" + "---|" * len(columns)]


def _detection_cells(method):
    return [_cell(method["recall"]), _cell(method["false_alarm"]),
            _difference(method["recall_minus_false_alarm"])]


def summary(data):
    def score(value):
        return f"{_count(value)} ({value['rate']:.1%})"

    pooled = data["attribution"]["test"]["pooled"]
    step = pooled["engine_minus_positional"]["step"]
    test = data["fresh"]["test"]
    fresh_pooled = test["pooled"]
    ag2 = test["AG2"]["minus_length"]["engine"]
    recall = {name: score(test[name]["methods"]["engine"]["recall"]) for name in FRAMEWORKS[:2]}
    false_alarms = score(fresh_pooled["methods"]["engine"]["false_alarm"])
    return (
        f"**On the frozen Who&When test half ({pooled['n']} runs pooled), the engine's "
        f"step-level accuracy was {score(pooled['engine']['step'])} versus "
        f"{score(pooled['positional']['step'])} for the fixed-index baseline "
        f"(paired difference {_difference(step)}), so {_comparison(step, 'that baseline')}. "
        f"On the fresh frozen MAD test set ({fresh_pooled['n_failed']} failed and "
        f"{fresh_pooled['n_clean']} clean runs pooled), engine recall was {recall['AG2']} on AG2 "
        f"and {recall['MetaGPT']} on MetaGPT, with {false_alarms} pooled false alarms. "
        f"On AG2, the engine minus step count difference in recall minus false alarms was "
        f"{_difference(ag2)}, so {_comparison(ag2, 'the step-count baseline')}.**"
    )


def attribution(data):
    results = data["attribution"]
    test, meta = results["test"], results["meta"]
    ag2, hand_crafted = SUBSETS[:2]
    indices = " / ".join(str(meta["fits"][subset]["positional_index"]) for subset in SUBSETS[:2])
    agents = " / ".join(meta["fits"][subset]["majority_agent"] for subset in SUBSETS[:2])
    lines = [
        f"Frozen test half: {test[ag2]['n']} AG2 runs, {test[hand_crafted]['n']} hand-crafted Magentic-One runs.",
        "",
        *_header(["Method", *ATTRIBUTION_COLUMNS, "Pooled agent", "Pooled step"]),
    ]
    for key, label in (
        ("engine", f"Engine (rule {meta['chosen_rule']}, chosen on dev)"),
        ("positional", f"Fixed message index fit on dev ({indices})"),
        ("majority_agent", f"Most-blamed agent on dev ({agents})"),
    ):
        cells = [label]
        for subset in SUBSETS:
            method = test[subset][key]
            cells.extend([_cell(method["agent"]), _cell(method["step"]) if "step" in method else "n/a"])
        lines.append(_row(cells))
    lines.append(_row(["Random guess (expected)", *(
        f"{test[subset]['random_expected'][metric]:.1%}"
        for subset in SUBSETS for metric in ("agent", "step")
    )]))
    if "judge" in data:
        judge = data["judge"]["summary"]
        lines.append(_row(["Qwen2.5-7B-Instruct, all-at-once (this test half)", *(
            _cell(judge[subset][metric]) for subset in SUBSETS for metric in ("agent", "step")
        )]))

    lines.extend([
        "",
        "**Published (Zhang et al. 2025, Table 1, GPT-4o, without ground truth, all runs of each subset)**",
        "",
        *_header(["Method", *ATTRIBUTION_COLUMNS]),
    ])
    published = meta["published_table1_gpt4o_without_ground_truth"]
    for method in ("Random", "All-at-Once (GPT-4o)", "Step-by-Step (GPT-4o)", "Binary Search (GPT-4o)"):
        lines.append(_row([method, *(f"{rate:.2f}%" for subset in SUBSETS[:2] for rate in published[method][subset])]))

    pooled = test["pooled"]
    step = pooled["engine_minus_positional"]["step"]
    agent = pooled["engine_minus_positional"]["agent"]
    flagged = pooled["flagged"]
    lines.extend([
        "",
        f"Engine minus fixed index, pooled: step {_difference(step)}, agent {_difference(agent)}. "
        f"For step accuracy, {_comparison(step, 'the fixed-index baseline')}. "
        f"For agent accuracy, {_comparison(agent, 'the fixed-index baseline')}.",
        "",
        f"On the {flagged['n']} of {pooled['n']} test runs where a pattern fired: "
        f"engine step {_count(flagged['engine_step'])}, fixed index step {_count(flagged['positional_step'])}; "
        f"engine agent {_count(flagged['engine_agent'])}, fixed index agent {_count(flagged['positional_agent'])}.",
    ])
    return "\n".join(lines)


def fresh(data):
    results = data["fresh"]
    test = results["test"]
    thresholds = results["meta"]["thresholds_fit_on_dev"]
    lines = _header(["Framework", *DETECTION_COLUMNS])
    comparisons = []
    for framework in FRAMEWORKS:
        group = test[framework]
        if framework == "pooled":
            name = "Pooled (mixes frameworks)"
            length = combined = "per-framework t"
        else:
            name = framework
            length = f"t fit on dev: {thresholds[framework]['length']}"
            combined = f"t = {thresholds[framework]['engine_or_length']}"
        for key, label in (
            ("engine", "Engine (any pattern)"),
            ("length", f"Step count > t ({length})"),
            ("engine_or_length", f"Engine or step count > t ({combined})"),
        ):
            lines.append(_row([name, label, *_detection_cells(group["methods"][key])]))
        engine = group["minus_length"]["engine"]
        combined = group["minus_length"]["engine_or_length"]
        comparisons.extend([
            "",
            f"{name}: engine minus step count {_difference(engine)}; "
            f"engine-or-length minus step count {_difference(combined)}. "
            f"Here, {_comparison(engine, 'the step-count baseline')}.",
        ])
    pooled = test["pooled"]
    patterns = ", ".join(f"{name} {count}" for name, count in
                         sorted(pooled["pattern_fires"].items(), key=lambda item: (-item[1], item[0])))
    lines.extend(comparisons)
    lines.extend(["", f"Patterns that fired on the test set: {patterns or 'none'}; "
                      f"conversion failures: {pooled['conversion_failed']}."])
    return "\n".join(lines)


def magentic(data):
    mad = data["magentic"]["metrics"]["test"]["all"]["mad"]
    discrimination = mad["discrimination"]
    baseline = mad["length_baseline"]
    if "current_engine" not in discrimination or "engine_minus_baseline" not in baseline:
        return "Run eval/reproduce.sh to generate the current evaluation results."

    engines = {
        "flag_rate": "Engine, previous loop rule (any tool name 3+ times)",
        "current_engine": "Engine, current loop rule (same args or same result 3+ times)",
    }
    baseline_label = (
        f"Step-count baseline (more than {baseline['threshold']} steps, cut-off fit on the dev half)"
    )
    counts = discrimination["flag_rate"]
    lines = [
        "Magentic-One test half of MAD (tuned: it shaped the current loop rule): "
        f"{counts['recall']['n']} failed, {counts['false_alarm']['n']} clean.",
        "",
        *_header(DETECTION_COLUMNS),
    ]
    for key, label in engines.items():
        lines.append(_row([label, *_detection_cells(discrimination[key])]))
    lines.append(_row([baseline_label, *_detection_cells(baseline)]))

    for key, label in engines.items():
        value = baseline["engine_minus_baseline"][key]
        if value["rate"] is None:
            verdict = "The paired interval is unavailable."
        elif _verdict(value) == "no better than":
            verdict = "The interval includes 0, so it does not beat the step-count baseline."
        elif _verdict(value) == "better than":
            verdict = "It beats the step-count baseline."
        else:
            verdict = "It is worse than the step-count baseline."
        lines.extend(["", f"{label} minus baseline: {_difference(value)}. {verdict}"])
    return "\n".join(lines)


def render_all(root=Path(__file__).parent):
    def load(filename):
        return json.loads((root / "eval" / filename).read_text(encoding="utf-8"))

    data = {
        "attribution": load("attribution_results.json"),
        "fresh": load("fresh_results.json"),
        "magentic": load("results.json"),
    }
    try:
        data["judge"] = load("llm_judge_results.json")
    except FileNotFoundError:
        pass
    return {render.__name__: render(data) for render in (summary, attribution, fresh, magentic)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check README blocks without writing")
    args = parser.parse_args()
    path = Path(__file__).parent / "README.md"
    readme = path.read_bytes()
    stale = False
    for name, markdown in render_all().items():
        start = f"<!-- table:{name} -->".encode()
        end = f"<!-- /table:{name} -->".encode()
        before, marker, rest = readme.partition(start)
        block, closing, after = rest.partition(end)
        if not marker or not closing:
            print(f"README.md: missing markers for {name}")
            return 1
        expected = f"\n{markdown}\n".encode("utf-8")
        if args.check and block != expected:
            print(f"README.md: {name} block differs")
            stale = True
        readme = before + marker + expected + closing + after
    if not args.check:
        path.write_bytes(readme)
    return int(stale)


if __name__ == "__main__":
    raise SystemExit(main())
