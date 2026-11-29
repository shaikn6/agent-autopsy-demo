"""Fixed-seed dev/test splits for the attribution benchmark and the fresh MAD set.

Who&When (184 failed runs): split 50/50 within each subset. Used for step-level failure attribution. These runs
had already been run through the engine (eval/results.json), and before the split was frozen one exploration pass
printed the overall distribution of mistake_agent / mistake_step and checked that mistake_step is 0-based; no
attribution rule was scored before the freeze.

Fresh MAD set: the AG2 (MathChat: GSM, Olympiad, MMLU) and MetaGPT (ProgramDev) traces of mcemri/MAD, which no
earlier evaluation in this repository read. Duplicate trajectories are dropped (first row kept); 40% dev, 60% test
within each framework. The test files' sha256 are recorded in frozen/ before any scorer runs on them.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261124
FRESH_FRAMEWORKS = ("AG2", "MetaGPT")
FRESH_TEST_FRACTION = 0.6


def _split(ids, test_fraction):
    ids = sorted(ids)
    random.Random(SEED).shuffle(ids)
    cut = round(len(ids) * (1 - test_fraction))
    return set(ids[:cut]), set(ids[cut:])


def whowhen_split(ids_by_subset):
    """Return {id: 'dev'|'test'} for Who&When ids grouped by subset."""
    split = {}
    for ids in ids_by_subset.values():
        dev, test = _split(ids, 0.5)
        split.update({i: "dev" for i in dev} | {i: "test" for i in test})
    return split


def fresh_mad_rows(mad_json):
    """Yield deduplicated AG2/MetaGPT rows of MAD as canonical dicts."""
    rows = json.loads(Path(mad_json).read_text())
    seen = set()
    for index, row in enumerate(rows):
        if row["mas_name"] not in FRESH_FRAMEWORKS:
            continue
        trajectory = row["trace"]["trajectory"]
        if trajectory in seen:
            continue
        seen.add(trajectory)
        yield {"id": f"mad-{row['mas_name']}:{row['trace_id']}:{index}", "mas_name": row["mas_name"],
               "llm_name": row["llm_name"], "benchmark_name": row["benchmark_name"],
               "mast_annotation": row["mast_annotation"], "trajectory": trajectory}


def canonical(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mad-json", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = list(fresh_mad_rows(args.mad_json))
    split = {}
    for mas in FRESH_FRAMEWORKS:
        dev, test = _split([r["id"] for r in rows if r["mas_name"] == mas], FRESH_TEST_FRACTION)
        split.update({i: "dev" for i in dev} | {i: "test" for i in test})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dev", "test"):
        part = sorted((r for r in rows if split[r["id"]] == name), key=lambda r: r["id"])
        data = canonical(part)
        (args.out_dir / f"mad_fresh_{name}.jsonl").write_bytes(data)
        print(f"mad_fresh_{name}.jsonl sha256={hashlib.sha256(data).hexdigest()} bytes={len(data)} n={len(part)}")


if __name__ == "__main__":
    main()
