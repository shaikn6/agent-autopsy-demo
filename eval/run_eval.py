"""Offline evaluation of the frozen message mapping against labelled traces."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
from autopsy import patterns as engine_patterns
from eval import convert

SEED = 0
FLAGS = ("flag_rate", "flag_rate_no_tool_name_loop", "current_engine")
REPETITION = {"INFINITE_LOOP", "REDUNDANT_TOOL_CALL", "EMPTY_TOOL_LOOP"}


def wilson(k, n):
    if not n:
        return [0, 1]
    z = 1.96
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [0.0 if k == 0 else max(0.0, center - radius),
            1.0 if k == n else min(1.0, center + radius)]


def metric(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def flagged(row, no_tool=False):
    return bool(set(row["patterns"]) - {"INFINITE_LOOP"}
                or ("prompt" in row["loop_rules"] if no_tool else row["loop_rules"]))


def current_flagged(row):
    return bool(row.get("current_patterns", row["patterns"]))


PREDICTORS = dict(zip(FLAGS, (flagged, lambda r: flagged(r, True), current_flagged)))


def percentile(values, fraction):
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap(positive, negative):
    if not positive or not negative:
        return {"rate": None, "ci95": [-1, 1]}
    rng = random.Random(SEED)
    differences = sorted(
        sum(rng.choices(positive, k=len(positive))) / len(positive)
        - sum(rng.choices(negative, k=len(negative))) / len(negative)
        for _ in range(2000))
    return {"rate": sum(positive) / len(positive) - sum(negative) / len(negative),
            "ci95": [percentile(differences, 0.025), percentile(differences, 0.975)]}


def paired_bootstrap(positive, negative, predict, baseline):
    if not positive or not negative:
        return {"rate": None, "ci95": [-2, 2]}
    # Sampling a prediction difference by trace pairs both methods in each draw.
    return bootstrap([int(predict(r)) - int(baseline(r)) for r in positive],
                     [int(predict(r)) - int(baseline(r)) for r in negative])


def agreement(rows, code, names, no_tool=False, current=False):
    counts = dict.fromkeys(("TP", "FP", "FN", "TN"), 0)
    for row in rows:
        label = row["labels"]["mast"].get(code)
        if label is None:
            continue
        active = set(row.get("current_patterns", row["patterns"]) if current else row["patterns"])
        if no_tool and "prompt" not in row["loop_rules"]:
            active.discard("INFINITE_LOOP")
        predicted = bool(active & names)
        counts[("TP" if predicted else "FN") if label else
               ("FP" if predicted else "TN")] += 1
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))
    return {**counts, "sensitivity": metric(tp, tp + fn),
            "specificity": metric(tn, tn + fp), "precision": metric(tp, tp + fp)}


def dataset_metrics(rows, pattern_names):
    rates = {
        FLAGS[0]: metric(sum(flagged(r) for r in rows), len(rows)),
        FLAGS[1]: metric(sum(flagged(r, True) for r in rows), len(rows)),
        FLAGS[2]: metric(sum(current_flagged(r) for r in rows), len(rows)),
    }
    fires = {name: metric(sum(name in r["patterns"] for r in rows), len(rows))
             for name in pattern_names}
    for rule in ("tool_name", "prompt"):
        fires[f"INFINITE_LOOP[{rule}]"] = metric(
            sum(rule in r["loop_rules"] for r in rows), len(rows))
    current_fires = {name: metric(sum(name in r["current_patterns"] for r in rows), len(rows))
                     for name in pattern_names}
    return {**rates, "patterns": fires, "patterns_current_engine": current_fires}


def mad_metrics(rows):
    positives = [r for r in rows if not r["labels"]["clean"] and not r["labels"]["has_null"]]
    negatives = [r for r in rows if r["labels"]["clean"]]
    discrimination = {}
    for key, predict in PREDICTORS.items():
        pos = [predict(r) for r in positives]
        neg = [predict(r) for r in negatives]
        discrimination[key] = {"recall": metric(sum(pos), len(pos)),
                               "false_alarm": metric(sum(neg), len(neg)),
                               "recall_minus_false_alarm": bootstrap(pos, neg)}
    return {"discrimination": discrimination, "agreement": {
        "1.3_step_repetition": agreement(rows, "1.3", REPETITION),
        "1.3_step_repetition_no_tool_name_loop": agreement(rows, "1.3", REPETITION, True),
        "1.3_step_repetition_current_engine": agreement(rows, "1.3", REPETITION, current=True),
        "2.3_task_derailment": agreement(rows, "2.3", {"GOAL_DRIFT"})}}


def length_baseline(dev, rows):
    """Flag n_steps > threshold; fit on dev only, breaking ties toward fewer flags."""
    positive = [r["n_steps"] for r in dev
                if not r["labels"]["clean"] and not r["labels"]["has_null"]]
    negative = [r["n_steps"] for r in dev if r["labels"]["clean"]]
    threshold = None
    if positive and negative:
        candidates = {0, *positive, *negative}
        threshold = max(candidates, key=lambda t: (
            sum(n > t for n in positive) / len(positive)
            - sum(n > t for n in negative) / len(negative), t))
    def predict_baseline(row):
        return row["n_steps"] > threshold

    positives = [r for r in rows if threshold is not None
                 and not r["labels"]["clean"] and not r["labels"]["has_null"]]
    negatives = [r for r in rows if threshold is not None and r["labels"]["clean"]]
    pos = [predict_baseline(r) for r in positives]
    neg = [predict_baseline(r) for r in negatives]
    return {"threshold": threshold, "recall": metric(sum(pos), len(pos)),
            "false_alarm": metric(sum(neg), len(neg)),
            "recall_minus_false_alarm": bootstrap(pos, neg),
            "engine_minus_baseline": {
                key: paired_bootstrap(positives, negatives, predict, predict_baseline)
                for key, predict in PREDICTORS.items()}}


def evaluate_trace(item):
    report = app.replay_trace(item["trace"])
    findings = report.failure_patterns
    tool_names = {n["id"]: n["metadata"]["tool_name"] for n in report.graph["nodes"]
                  if n["type"] == "TOOL_CALL"}
    counts = Counter(tool_names.values())
    legacy_loops = {name for name, count in counts.items()
                    if count >= engine_patterns.FailurePatternDetector.LOOP_REPEAT_THRESHOLD}
    rules = set()
    if legacy_loops:
        rules.add("tool_name")
    if any(p.name == "INFINITE_LOOP" and p.step_ids[0] not in tool_names for p in findings):
        rules.add("prompt")

    # The historical detector suppressed redundant calls for tools it flagged by name.
    legacy_patterns = {
        p.name for p in findings
        if p.name != "INFINITE_LOOP"
        and (p.name != "REDUNDANT_TOOL_CALL" or tool_names[p.step_ids[0]] not in legacy_loops)
    }
    if rules:
        legacy_patterns.add("INFINITE_LOOP")
    n_steps = len(item["trace"]["steps"])
    row = {"id": item["id"], "dataset": item["dataset"], "n_steps": n_steps,
           "over_100": n_steps > 100,
           "split": "dev" if int(hashlib.sha1(item["id"].encode()).hexdigest(), 16) % 2 == 0 else "test",
           "patterns": sorted(legacy_patterns),
           "current_patterns": sorted({p.name for p in findings}),
           "loop_rules": sorted(rules)}
    if item["dataset"] == "mad-magentic":
        row["labels"] = item["labels"]
    return row


def format_rate(value):
    rate = value["rate"]
    if rate is None:
        return "n/a"
    lo, hi = value["ci95"]
    count = f" {value['k']}/{value['n']}" if "k" in value else ""
    return f"{rate:.1%} [{lo:.1%}, {hi:.1%}]{count}"


def print_summary(metrics):
    for length, block in metrics["all"].items():
        print(f"\nall / {length} (95% intervals)")
        for dataset, rates in block["datasets"].items():
            print(f"  {dataset}: flag {format_rate(rates[FLAGS[0]])}; "
                  f"no tool-name loop {format_rate(rates[FLAGS[1]])}; "
                  f"current engine {format_rate(rates[FLAGS[2]])}")
            for key, label in (("patterns", "top"), ("patterns_current_engine", "current engine top")):
                top = sorted(rates[key].items(), key=lambda p: (-p[1]["k"], p[0]))[:5]
                print(f"    {label}: " + "; ".join(f"{name} {format_rate(m)}" for name, m in top))
        for flag, values in block["mad"]["discrimination"].items():
            print(f"  MAD {flag}: " + "; ".join(
                f"{key} {format_rate(value)}" for key, value in values.items()))
        baseline = block["mad"]["length_baseline"]
        print(f"  MAD length baseline (n_steps > {baseline['threshold']}, dev fit): "
              + "; ".join(f"{key} {format_rate(baseline[key])}" for key in
                          ("recall", "false_alarm", "recall_minus_false_alarm")))
        for flag, value in baseline["engine_minus_baseline"].items():
            print(f"  MAD {flag} minus baseline: {format_rate(value)}")
        for name, row in block["mad"]["agreement"].items():
            counts = " ".join(f"{key}={row[key]}" for key in ("TP", "FP", "FN", "TN"))
            rates = "; ".join(f"{key} {format_rate(row[key])}"
                              for key in ("sensitivity", "specificity", "precision"))
            print(f"  agreement {name}: {counts}; {rates}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whowhen-dir", required=True, type=Path)
    parser.add_argument("--mad-json", required=True, type=Path)
    parser.add_argument("--out", default=Path("eval/results.json"), type=Path)
    parser.add_argument("--allow-fallback", action="store_true",
                        help="Allow bag-of-words goal drift if the embedding model cannot load.")
    args = parser.parse_args()
    embedding_available = engine_patterns._get_embedder() is not None
    if not embedding_available and not args.allow_fallback:
        parser.error(
            f"GOAL_DRIFT could not load {engine_patterns._EMBED_MODEL_NAME} with HF_HUB_OFFLINE=1. "
            "Cache the model before running the evaluator or pass --allow-fallback to use bag-of-words."
        )
    app.MAX_STEPS = 10**9
    rows = []
    input_paths = [args.mad_json]
    for subset in ("Algorithm-Generated", "Hand-Crafted"):
        path = args.whowhen_dir / f"{subset}.parquet"
        input_paths.append(path)
        rows.extend(evaluate_trace(t) for t in convert.whowhen_traces(path, subset))
    rows.extend(evaluate_trace(t) for t in convert.mad_magentic_traces(args.mad_json))
    pairs = convert.mad_magentic_duplicates(args.mad_json)
    duplicate_annotations = {
        "n_pairs": len(pairs),
        "exact_label_match": metric(sum(all(a.get(c) == b.get(c) for c in convert.CODES)
                                        for a, b in pairs), len(pairs)),
        "clean_status_match": metric(sum(
            all(a.get(c) == 0 for c in convert.CODES)
            == all(b.get(c) == 0 for c in convert.CODES) for a, b in pairs), len(pairs)),
        **{code: metric(sum(a.get(code) == b.get(code) for a, b in pairs), len(pairs))
           for code in ("1.3", "2.3")}}
    names = sorted({p for row in rows for key in ("patterns", "current_patterns") for p in row[key]})
    datasets = ("whowhen-ag2", "whowhen-handcrafted", "mad-magentic", "whowhen-pooled")
    metrics = {}
    for split in ("all", "dev", "test"):
        metrics[split] = {}
        for length in ("all", "le100"):
            selected = [r for r in rows if (split == "all" or r["split"] == split)
                        and (length == "all" or r["n_steps"] <= 100)]
            grouped = {d: [r for r in selected if r["dataset"] == d or
                          (d == "whowhen-pooled" and r["dataset"].startswith("whowhen-"))]
                       for d in datasets}
            metrics[split][length] = {
                "datasets": {d: dataset_metrics(group, names) for d, group in grouped.items()},
                "mad": {**mad_metrics(grouped["mad-magentic"]),
                        "length_baseline": length_baseline(
                            [r for r in rows if r["dataset"] == "mad-magentic"
                             and r["split"] == "dev"
                             and (length == "all" or r["n_steps"] <= 100)],
                            grouped["mad-magentic"])}}
    result = {"meta": {
        "mapping_summary": "Frozen message mapping: task messages become goal decisions; executor and surfer messages become tool calls with the preceding kept content as request, with explicit execution or surfing failures followed by errors. Other messages become calls with cumulative speaker-tagged prompts; termination becomes a decision. Boilerplate and runner lines are dropped; tokens, context windows and latency are not inferred. Who&When contains failed runs; MAD labels are MAST codes from a judge and agreement is not ground-truth causal attribution.",
        "dataset_sources": ["Kevin355/Who_and_When (HF, MIT per GitHub repo mingyin1/Agents_Failure_Attribution)",
                            "mcemri/MAD (HF, CC-BY-4.0)"],
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in input_paths},
        "counts": {d: sum(r["dataset"] == d for r in rows) for d in datasets[:-1]},
        "mad_duplicate_annotations": duplicate_annotations,
        "goal_drift_backend": "embedding" if embedding_available else "bag-of-words",
        "seed": SEED, "bootstrap_resamples": 2000}, "metrics": metrics, "traces": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print_summary(metrics)
    print(f"\nMAD duplicate annotations ({len(pairs)} pairs): " + "; ".join(
        f"{key} {format_rate(value)}" for key, value in duplicate_annotations.items()
        if key != "n_pairs"))


if __name__ == "__main__":
    main()
