"""Step-level failure attribution on Who&When (Zhang et al., 2025, arXiv:2505.00212).

Protocol (fixed before any rule was scored; see frozen/whowhen_attribution_protocol.txt):
- Data: Kevin355/Who_and_When at a pinned revision, split 50/50 within each subset by eval/splits.py
  (seed 20261124). The test file's sha256 is in frozen/ and is checked before scoring.
- A prediction is a message index of the run's history. Step-level accuracy: the index equals mistake_step
  (0-based). Agent-level accuracy: the speaker of the predicted message equals mistake_agent after lowercasing
  and dropping a trailing parenthesis ("Orchestrator (thought)" -> "orchestrator").
- Engine rules: anchor = earliest step implicated by any pattern, or the first step of the most severe pattern;
  a tool step is blamed on the tool message itself or on the message that requested it; when no pattern fires
  the prediction falls back to the positional baseline or to the last message. The combination is chosen on
  dev by step-level accuracy (ties: agent-level, then grid order) and scored once on test.
- Baselines: expected accuracy of a uniformly random message / speaker; a fixed message index per subset fit on
  dev; the most-blamed agent per subset on dev (agent-level only). Published LLM baselines are quoted from the
  paper's Table 1 (GPT-4o, without ground truth), which covers all runs of each subset, not this test half.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import convert, splits
from eval.run_eval import SEED, metric, percentile
import app
from autopsy import patterns as engine_patterns

SUBSETS = ("Algorithm-Generated", "Hand-Crafted")
SEVERITY = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
GRID = [(anchor, owner, fallback) for anchor in ("earliest", "severity")
        for owner in ("tool", "requester") for fallback in ("positional", "last")]
# Zhang et al. 2025, Table 1, GPT-4o, "without ground truth" columns (accuracy in %, all runs of each subset).
PUBLISHED = {
    "Random": {"Algorithm-Generated": (29.10, 19.06), "Hand-Crafted": (12.00, 4.16)},
    "All-at-Once (GPT-4o)": {"Algorithm-Generated": (51.12, 13.53), "Hand-Crafted": (53.44, 3.51)},
    "Step-by-Step (GPT-4o)": {"Algorithm-Generated": (26.02, 15.31), "Hand-Crafted": (32.75, 8.77)},
    "Binary Search (GPT-4o)": {"Algorithm-Generated": (30.11, 16.59), "Hand-Crafted": (36.21, 6.90)},
}


def norm(name):
    return re.sub(r"\s*\(.*\)\s*$", "", str(name)).strip().lower()


def load_runs(whowhen_dir):
    import pandas as pd

    runs = []
    for subset in SUBSETS:
        frame = pd.read_parquet(Path(whowhen_dir) / f"{subset}.parquet")
        traces = {t["id"]: t for t in convert.whowhen_traces(Path(whowhen_dir) / f"{subset}.parquet", subset)}
        for index, row in frame.iterrows():
            ident = f"{subset}:{row['question_ID']}:{index}"
            history = [{k: str(v) for k, v in m.items()} for m in row["history"]]
            speakers = [(m.get("name") or m["role"]) if subset == SUBSETS[0] else m["role"] for m in history]
            runs.append({"id": ident, "subset": subset, "mistake_agent": row["mistake_agent"],
                         "mistake_step": row["mistake_step"], "history": history,
                         "speakers": speakers, "trace": traces[ident]["trace"]})
    return runs


def frozen_sha(path):
    return re.search(r"sha256=([0-9a-f]{64})", Path(path).read_text()).group(1)


def engine_view(run):
    """Run the engine; return per-step (source_index, type) and the patterns with source indices."""
    steps = run["trace"]["steps"]
    report = app.replay_trace(run["trace"])
    node_ids = [n["id"] for n in report.graph["nodes"]][1:-1]  # drop START and END
    position = dict(zip(node_ids, range(len(steps))))
    found = [{"name": p.name, "severity": p.severity,
              "steps": [position[s] for s in p.step_ids if s in position]} for p in report.failure_patterns]
    return [(s["source_index"], s["type"]) for s in steps], [p for p in found if p["steps"]]


def owner_index(step, steps, owner):
    source, kind = steps[step]
    if owner == "tool" or kind not in ("TOOL_CALL", "ERROR"):
        return source
    earlier = [i for i, t in steps if i < source and t not in ("TOOL_CALL", "ERROR")]
    return max(earlier) if earlier else source


def engine_predict(run, rule, positional_k):
    anchor, owner, fallback = rule
    steps, found = run["engine"]
    if not found:
        return min(positional_k, len(run["history"]) - 1) if fallback == "positional" else len(run["history"]) - 1
    if anchor == "earliest":
        step = min(s for p in found for s in p["steps"])
    else:
        top = min(found, key=lambda p: (SEVERITY.get(p["severity"], 9), min(p["steps"])))
        step = min(top["steps"])
    return owner_index(step, steps, owner)


def score(run, index):
    return (int(norm(run["speakers"][index]) == norm(run["mistake_agent"])),
            int(index == int(run["mistake_step"])))


def fit_positional(dev):
    longest = max(len(r["history"]) for r in dev)
    return max(range(longest), key=lambda k: (
        sum(min(k, len(r["history"]) - 1) == int(r["mistake_step"]) for r in dev), -k))


def fit_majority(dev):
    counts = {}
    for r in dev:
        counts[norm(r["mistake_agent"])] = counts.get(norm(r["mistake_agent"]), 0) + 1
    return max(sorted(counts), key=lambda a: counts[a])


def paired(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(SEED)
    draws = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(2000))
    return {"rate": sum(diffs) / len(diffs), "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)]}


def evaluate(runs, rule, fits):
    """Per-run (agent, step) correctness for every method on *runs*."""
    out = {"engine": [], "positional": [], "majority_agent": []}
    for r in runs:
        k, majority = fits[r["subset"]]
        out["engine"].append(score(r, engine_predict(r, rule, k)))
        positional = min(k, len(r["history"]) - 1)
        out["positional"].append(score(r, positional))
        speakers = [norm(s) for s in r["speakers"]]
        out["majority_agent"].append((int(majority == norm(r["mistake_agent"])) if majority in speakers
                                      else score(r, positional)[0], None))
    return out


def summarize(runs, results):
    block = {"n": len(runs),
             "random_expected": {
                 "agent": sum(1 / len({norm(s) for s in r["speakers"]}) for r in runs) / len(runs),
                 "step": sum(1 / len(r["history"]) for r in runs) / len(runs)}}
    for method, rows in results.items():
        block[method] = {"agent": metric(sum(a for a, _ in rows), len(rows))}
        if rows and rows[0][1] is not None:
            block[method]["step"] = metric(sum(s for _, s in rows), len(rows))
    engine, positional, majority = (results[m] for m in ("engine", "positional", "majority_agent"))
    block["engine_minus_positional"] = {
        "agent": paired([a for a, _ in engine], [a for a, _ in positional]),
        "step": paired([s for _, s in engine], [s for _, s in positional])}
    block["engine_minus_majority_agent"] = {"agent": paired([a for a, _ in engine], [a for a, _ in majority])}
    flagged = [i for i, r in enumerate(runs) if r["engine"][1]]
    block["flagged"] = {"n": len(flagged),
                        "engine_step": metric(sum(engine[i][1] for i in flagged), len(flagged)),
                        "positional_step": metric(sum(positional[i][1] for i in flagged), len(flagged)),
                        "engine_agent": metric(sum(engine[i][0] for i in flagged), len(flagged)),
                        "positional_agent": metric(sum(positional[i][0] for i in flagged), len(flagged))}
    return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whowhen-dir", required=True, type=Path)
    parser.add_argument("--out", default=Path("eval/attribution_results.json"), type=Path)
    parser.add_argument("--dev-only", action="store_true", help="Score dev only (pipeline checks).")
    args = parser.parse_args()
    if engine_patterns._get_embedder() is None:
        parser.error("GOAL_DRIFT embedding model is not cached; run eval/reproduce.sh first.")
    app.MAX_STEPS = 10**9
    runs = load_runs(args.whowhen_dir)
    split = splits.whowhen_split({s: [r["id"] for r in runs if r["subset"] == s] for s in SUBSETS})
    test = sorted((r for r in runs if split[r["id"]] == "test"), key=lambda r: r["id"])
    canonical = splits.canonical([{k: r[k] for k in ("id", "mistake_agent", "mistake_step", "history")}
                                  for r in test])
    expected = frozen_sha(Path(__file__).resolve().parents[1] / "frozen" / "whowhen_attribution_test.sha256.txt")
    actual = hashlib.sha256(canonical).hexdigest()
    if actual != expected:
        raise SystemExit(f"Who&When test file sha256 {actual} does not match the frozen {expected}")
    dev = [r for r in runs if split[r["id"]] == "dev"]
    label_check = {s: metric(sum(norm(r["speakers"][int(r["mistake_step"])]) == norm(r["mistake_agent"])
                                 for r in runs if r["subset"] == s and int(r["mistake_step"]) < len(r["history"])),
                             sum(r["subset"] == s for r in runs)) for s in SUBSETS}
    for r in runs:
        r["engine"] = engine_view(r)
    fits = {s: (fit_positional([r for r in dev if r["subset"] == s]),
                fit_majority([r for r in dev if r["subset"] == s])) for s in SUBSETS}
    grid = {}
    for rule in GRID:
        rows = evaluate(dev, rule, fits)["engine"]
        grid["/".join(rule)] = {"step": sum(s for _, s in rows) / len(rows), "agent": sum(a for a, _ in rows) / len(rows)}
    chosen = max(GRID, key=lambda rule: (grid["/".join(rule)]["step"], grid["/".join(rule)]["agent"],
                                         -GRID.index(rule)))
    result = {"meta": {
        "protocol": __doc__.strip(), "test_sha256": actual, "seed_split": splits.SEED, "seed_bootstrap": SEED,
        "label_check_speaker_at_mistake_step_matches_agent": label_check,
        "dev_grid": grid, "chosen_rule": "/".join(chosen),
        "fits": {s: {"positional_index": k, "majority_agent": a} for s, (k, a) in fits.items()},
        "published_table1_gpt4o_without_ground_truth": PUBLISHED,
        "note": "Held-out labels on traces the engine had already been run on (flag rates in eval/results.json). "
                "Before the split was frozen, one exploration pass printed the overall mistake_agent / "
                "mistake_step distribution and checked the 0-based step index; no attribution rule was scored "
                "before the freeze."}}
    parts = {"dev": dev} if args.dev_only else {"dev": dev, "test": test}
    for name, part in parts.items():
        result[name] = {}
        for subset in (*SUBSETS, "pooled"):
            chosen_runs = [r for r in part if subset == "pooled" or r["subset"] == subset]
            result[name][subset] = summarize(chosen_runs, evaluate(chosen_runs, chosen, fits))
    result["per_run"] = [{"id": r["id"], "split": split[r["id"]],
                          "patterns": sorted({p["name"] for p in r["engine"][1]}),
                          "engine_index": engine_predict(r, chosen, fits[r["subset"]][0]),
                          "mistake_step": int(r["mistake_step"]), "mistake_agent": r["mistake_agent"]}
                         for r in runs if args.dev_only is False or split[r["id"]] == "dev"]
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("label check", {s: f"{m['k']}/{m['n']}" for s, m in label_check.items()})
    print("fits", fits)
    for rule, value in grid.items():
        print(f"dev grid {rule}: step {value['step']:.3f} agent {value['agent']:.3f}")
    print("chosen", "/".join(chosen))
    for name in parts:
        for subset, block in result[name].items():
            line = [f"{name} {subset} n={block['n']} random agent {block['random_expected']['agent']:.3f} "
                    f"step {block['random_expected']['step']:.3f}"]
            for method in ("engine", "positional", "majority_agent"):
                line.append(f"{method} " + " ".join(f"{k} {v['k']}/{v['n']}={v['rate']:.3f} "
                                                    f"[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]"
                                                    for k, v in block[method].items()))
            d = block["engine_minus_positional"]
            line.append("engine-positional " + " ".join(
                f"{k} {v['rate']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for k, v in d.items()))
            line.append(f"flagged n={block['flagged']['n']}")
            print("; ".join(line))


if __name__ == "__main__":
    main()
