"""All-at-once LLM-judge baseline for Who&When attribution with an open model (needs a GPU).

The prompt follows the paper's all-at-once method without ground truth (Zhang et al. 2025, arXiv:2505.00212) and was
fixed before any run was scored. The model reads the whole numbered history (each message cut to 1,500 characters, or
to 800 / 400 / 200 when the prompt would pass 30,000 tokens; Qwen2.5-7B reads 32,768) and names the responsible agent and the first wrong step. Greedy decoding; an unparseable reply counts as wrong.
Scored on the frozen Who&When test half only, with the same accuracy rules as eval/attribution.py.

Run (GPU): pip install torch transformers accelerate pandas pyarrow; python eval/llm_judge.py --whowhen-dir DIR
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
CHAR_CUTS = (1500, 800, 400, 200)
MAX_PROMPT_TOKENS = 30000
PROMPT = """You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem.
The problem is: {question}
Identify which agent made an error, at which step, and explain the reason for the error.
Here is the conversation, one entry per step:
{history}

Based on this conversation, please predict the following:
1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem.
2. In which step the mistake agent first made a mistake. Steps are numbered as shown above, starting at 0.
3. The reason for your prediction.
Please answer in the format below:
Agent Name: (Your prediction)
Step Number: (Your prediction)
Reason for Mistake: (Your reason)"""


def build_prompt(run, question, cut):
    lines = [f"Step {i} - {speaker}: {message['content'][:cut]}"
             for i, (speaker, message) in enumerate(zip(run["speakers"], run["history"]))]
    return PROMPT.format(question=question, history="\n".join(lines))


def parse(reply):
    agent = re.search(r"Agent Name:\s*\**\s*([^\n*]+)", reply)
    step = re.search(r"Step Number:\s*\**\s*(?:Step\s*)?(\d+)", reply)
    return (agent.group(1).strip() if agent else None), (int(step.group(1)) if step else None)


def main():
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from eval import attribution, splits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whowhen-dir", required=True, type=Path)
    parser.add_argument("--out", default=Path("eval/llm_judge_results.json"), type=Path)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N test runs (smoke test).")
    args = parser.parse_args()
    runs = attribution.load_runs(args.whowhen_dir)
    split = splits.whowhen_split({s: [r["id"] for r in runs if r["subset"] == s] for s in attribution.SUBSETS})
    test = sorted((r for r in runs if split[r["id"]] == "test"), key=lambda r: r["id"])
    expected = attribution.frozen_sha(Path(__file__).resolve().parents[1] / "frozen"
                                      / "whowhen_attribution_test.sha256.txt")
    canonical = splits.canonical([{k: r[k] for k in ("id", "mistake_agent", "mistake_step", "history")}
                                  for r in test])
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise SystemExit("Who&When test half does not match the frozen sha256")
    questions = {}
    for subset in attribution.SUBSETS:
        frame = pd.read_parquet(args.whowhen_dir / f"{subset}.parquet")
        questions.update({f"{subset}:{row['question_ID']}:{i}": str(row["question"]) for i, row in frame.iterrows()})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    rows = []
    for run in test[:args.limit]:
        for cut in CHAR_CUTS:
            messages = [{"role": "user", "content": build_prompt(run, questions[run["id"]], cut)}]
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
            if ids.shape[1] <= MAX_PROMPT_TOKENS:
                break
        ids = ids.to("cuda")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=200, do_sample=False)
        reply = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        agent, step = parse(reply)
        rows.append({"id": run["id"], "subset": run["subset"], "prompt_tokens": int(ids.shape[1]), "char_cut": cut,
                     "agent": agent, "step": step, "reply": reply,
                     "agent_correct": int(agent is not None and attribution.norm(agent) == attribution.norm(run["mistake_agent"])),
                     "step_correct": int(step is not None and step == int(run["mistake_step"]))})
        print(f"JUDGED {run['id']} tokens={ids.shape[1]} agent={agent!r} step={step} "
              f"ok={rows[-1]['agent_correct']}/{rows[-1]['step_correct']}", flush=True)
    summary = {}
    for subset in (*attribution.SUBSETS, "pooled"):
        part = [r for r in rows if subset == "pooled" or r["subset"] == subset]
        summary[subset] = {"agent": attribution.metric(sum(r["agent_correct"] for r in part), len(part)),
                           "step": attribution.metric(sum(r["step_correct"] for r in part), len(part)),
                           "unparsed": sum(r["agent"] is None or r["step"] is None for r in part)}
    result = {"meta": {"model": MODEL, "revision": REVISION, "char_cuts": CHAR_CUTS,
                       "max_prompt_tokens": MAX_PROMPT_TOKENS,
                       "decoding": "greedy, max_new_tokens 200", "prompt": PROMPT,
                       "test_sha256": expected},
              "summary": summary, "per_run": rows}
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
