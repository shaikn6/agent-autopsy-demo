"""Score the engine once on the fresh, frozen AG2/MetaGPT test set of mcemri/MAD.

Labels: a trace is "failed" when at least one MAST code is marked and none is missing, "clean" when all 14 are 0.
Methods, all fit on the dev file only:
- engine: flags a trace when any pattern fires (nothing is fit);
- step-count baseline: flags n_steps > t, t per framework maximising dev recall minus false alarms;
- engine or length: flags when the engine fires or n_steps > t, t fit the same way for the combined rule.
Results per framework are primary: pooling mixes two frameworks with different clean rates, so a rule that
only separates the frameworks would score well on the pooled set.
The test file's sha256 must match frozen/mad_fresh_test.sha256.txt.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import convert
from eval.run_eval import SEED, bootstrap, metric, paired_bootstrap
import app
from autopsy import patterns as engine_patterns

FRAMEWORKS = ("AG2", "MetaGPT")


def rows_from(path):
    """Score every row. Declared before the test file was read: a row that cannot be parsed or replayed (for
    example an empty trace) counts as not flagged with n_steps 0, and the count is reported."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        labels = convert.mad_fresh_labels(row)
        if labels["has_null"]:
            continue
        try:
            trace = convert.mad_fresh_trace(row)
            found, n_steps, failed_to_convert = app.replay_trace(trace).failure_patterns, len(trace["steps"]), False
        except Exception:
            found, n_steps, failed_to_convert = [], 0, True
        out.append({"id": row["id"], "framework": row["mas_name"], "failed": not labels["clean"],
                    "n_steps": n_steps, "patterns": sorted({p.name for p in found}),
                    "conversion_failed": failed_to_convert})
    return out


def youden(rows, flag):
    positive = [flag(r) for r in rows if r["failed"]]
    negative = [flag(r) for r in rows if not r["failed"]]
    return sum(positive) / len(positive) - sum(negative) / len(negative)


def fit_threshold(dev, with_engine):
    """Largest-score cut-off on dev; ties go to the larger cut-off (fewer flags)."""
    candidates = sorted({0, *(r["n_steps"] for r in dev)})
    return max(candidates, key=lambda t: (youden(dev, lambda r: (with_engine and bool(r["patterns"]))
                                                 or r["n_steps"] > t), t))


def discrimination(rows, flag):
    positive = [flag(r) for r in rows if r["failed"]]
    negative = [flag(r) for r in rows if not r["failed"]]
    return {"recall": metric(sum(positive), len(positive)), "false_alarm": metric(sum(negative), len(negative)),
            "recall_minus_false_alarm": bootstrap(positive, negative)}


def frozen_sha(path):
    return re.search(r"mad_fresh_test\.jsonl sha256=([0-9a-f]{64})", Path(path).read_text()).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-dir", required=True, type=Path, help="Directory written by eval/splits.py")
    parser.add_argument("--out", default=Path("eval/fresh_results.json"), type=Path)
    parser.add_argument("--dev-only", action="store_true", help="Score dev only (pipeline checks).")
    args = parser.parse_args()
    if engine_patterns._get_embedder() is None:
        parser.error("GOAL_DRIFT embedding model is not cached; run eval/reproduce.sh first.")
    app.MAX_STEPS = 10**9
    test_path = args.fresh_dir / "mad_fresh_test.jsonl"
    expected = frozen_sha(Path(__file__).resolve().parents[1] / "frozen" / "mad_fresh_test.sha256.txt")
    actual = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"fresh test file sha256 {actual} does not match the frozen {expected}")
    dev = rows_from(args.fresh_dir / "mad_fresh_dev.jsonl")
    thresholds = {f: {"length": fit_threshold([r for r in dev if r["framework"] == f], False),
                      "engine_or_length": fit_threshold([r for r in dev if r["framework"] == f], True)}
                  for f in FRAMEWORKS}
    methods = {
        "engine": lambda r: bool(r["patterns"]),
        "length": lambda r: r["n_steps"] > thresholds[r["framework"]]["length"],
        "engine_or_length": lambda r: bool(r["patterns"]) or r["n_steps"] > thresholds[r["framework"]]["engine_or_length"],
    }
    parts = {"dev": dev} if args.dev_only else {"dev": dev, "test": rows_from(test_path)}
    result = {"meta": {"protocol": __doc__.strip(), "test_sha256": actual, "seed_bootstrap": SEED,
                       "thresholds_fit_on_dev": thresholds,
                       "source": "mcemri/MAD@95118ac951421753cf1deb87ddea3b01e693c41b, AG2 + MetaGPT"}}
    for name, rows in parts.items():
        result[name] = {}
        for group in (*FRAMEWORKS, "pooled"):
            chosen = [r for r in rows if group == "pooled" or r["framework"] == group]
            positives = [r for r in chosen if r["failed"]]
            negatives = [r for r in chosen if not r["failed"]]
            result[name][group] = {
                "n_failed": len(positives), "n_clean": len(negatives),
                "methods": {m: discrimination(chosen, f) for m, f in methods.items()},
                "minus_length": {m: paired_bootstrap(positives, negatives, methods[m], methods["length"])
                                 for m in ("engine", "engine_or_length")},
                "pattern_fires": dict(Counter(p for r in chosen for p in r["patterns"])),
                "conversion_failed": sum(r["conversion_failed"] for r in chosen)}
    result["per_trace"] = [{**r, "split": name} for name, rows in parts.items() for r in rows]
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("thresholds", thresholds)
    for name in parts:
        for group, block in result[name].items():
            print(f"{name} {group}: failed {block['n_failed']} clean {block['n_clean']} fires {block['pattern_fires']} "
                  f"conversion_failed {block['conversion_failed']}")
            for m, d in block["methods"].items():
                print(f"  {m}: recall {d['recall']['k']}/{d['recall']['n']} {d['recall']['rate']:.3f} "
                      f"{[round(x, 3) for x in d['recall']['ci95']]}; false alarm {d['false_alarm']['k']}/"
                      f"{d['false_alarm']['n']} {d['false_alarm']['rate']:.3f} "
                      f"{[round(x, 3) for x in d['false_alarm']['ci95']]}; J {d['recall_minus_false_alarm']['rate']:+.3f} "
                      f"{[round(x, 3) for x in d['recall_minus_false_alarm']['ci95']]}")
            for m, d in block["minus_length"].items():
                print(f"  {m} minus length: {d['rate']:+.3f} {[round(x, 3) for x in d['ci95']]}")


if __name__ == "__main__":
    main()
