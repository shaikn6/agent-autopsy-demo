[![CI](https://github.com/shaikn6/agent-autopsy-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/shaikn6/agent-autopsy-demo/actions/workflows/ci.yml)
**Source:** github.com/shaikn6/agent-autopsy-demo

# 🔬 Agent Autopsy

Rule-based post-mortems for LLM agent traces: loops, error cascades, unrecovered errors, goal drift, redundant
tool calls, cost runaway. Deterministic detectors are the source of truth; an optional LLM layer explains them in
plain language.

<!-- table:summary -->
**On the frozen Who&When test half (92 runs pooled), the engine's step-level accuracy was 24/92 (26.1%) versus 24/92 (26.1%) for the fixed-index baseline (paired difference +0.0 pts [-5.4, 5.4]), so the engine is no better than that baseline. On the fresh frozen MAD test set (417 failed and 199 clean runs pooled), engine recall was 5/172 (2.9%) on AG2 and 3/245 (1.2%) on MetaGPT, with 0/199 (0.0%) pooled false alarms. On AG2, the engine minus step count difference in recall minus false alarms was -13.6 pts [-19.3, -7.8], so the engine is worse than the step-count baseline.**
<!-- /table:summary -->

Paste an agent trace (or load a bundled example) and the app replays it through the analysis engine in
`./autopsy` (`AgentTracer`, `ExecutionGraph`, `FailurePatternDetector`) and shows:

- **Detected failure patterns** with severity, affected steps and a recommendation:
  - `INFINITE_LOOP`: the same non-empty prompt repeats 3+ times, or a tool is called 3+ times with the same arguments or the same non-empty result
  - `TOKEN_EXPLOSION`: a single call uses 80% or more of its context window
  - `GOAL_DRIFT`: the last two non-empty LLM prompts both diverge from the first one (needs 3+ such prompts)
  - `ERROR_CASCADE`: 3+ consecutive error steps
  - `UNRECOVERED_ERROR`: the run ends after an error with no successful tool call afterwards (a tool result that is itself an error, such as `{"error": ...}` or text starting "Error", does not count as a recovery)
  - `REDUNDANT_TOOL_CALL`: the same tool is re-called with identical arguments after it already returned a usable result
  - `COST_RUNAWAY`: context usage is growing fast enough to fill the window within about 3 more calls (a projection)
  - `TOOL_STORM`: 10+ tool calls with at most 5 other steps in the whole trace, or 10+ tool calls within 5 consecutive non-tool steps
  - `EMPTY_TOOL_LOOP`: the same tool returns an empty result 3 times in a row
- A rule-based **post-mortem summary** (deterministic, no API keys)
- An **optional LLM root-cause explanation** (see "Deterministic vs LLM" below)
- An **execution graph**: the steps drawn as a left-to-right chain (traces are sequential), with the steps implicated
  in each pattern outlined in red

## Deterministic vs LLM-generated

- **Deterministic (source of truth).** Every pattern, severity, affected step and the post-mortem summary come from
  the rules in `autopsy/patterns.py`. `GOAL_DRIFT` compares prompts with CPU sentence embeddings (fastembed, ONNX,
  no torch), with a bag-of-words cosine fallback if the model cannot load. No API key is needed; the embedding
  model downloads the first time it is needed (then is cached), and the bag-of-words fallback runs if that download fails.
- **Generated (optional, explanatory only).** The "Explain root cause" button sends the detected patterns and a
  short trace digest to an LLM through the Hugging Face Inference API and asks it to narrate the likely root cause
  and the most important fix. It never overrides a detector and can be wrong. Without an `HF_TOKEN` secret, or when
  the model is unavailable, it falls back to a templated recap that is labelled as such. The model can be changed
  with `AUTOPSY_LLM_MODEL` (default `meta-llama/Llama-3.1-8B-Instruct`).

## Trace schema

```json
{
  "name": "my-agent",
  "steps": [
    { "type": "DECISION", "description": "Goal: ..." },
    { "type": "LLM_CALL", "model": "gpt-4o", "prompt": "...", "response": "...",
      "latency_ms": 820, "tokens": 140, "context_window": 128000 },
    { "type": "TOOL_CALL", "tool_name": "web_search", "args": {}, "result": null,
      "latency_ms": 120 },
    { "type": "ERROR", "error": "TimeoutError: ..." }
  ]
}
```

`latency_ms`, `tokens` and `context_window` must be finite, non-negative numbers; anything else is rejected with a
message that names the step and field. Step numbers in the report are 0-based positions in `steps`.

## Run locally

```bash
pip install -r requirements.txt      # exact pins; requirements.lock.txt is the full tested environment
python app.py
python -m pytest -q tests
```

Runs on free CPU hardware. The Space exposes one API endpoint, `/analyze`.

## Evaluation on outside data

All numbers below are generated from the result files in `eval/` by `evaluation_tables.py`; a test checks that this
README and the app show exactly those numbers. Intervals are 95% Wilson intervals for rates and 2,000-resample
bootstrap intervals (seed 0) for differences. The status of every evaluation set is listed at the end.

### 1. Which step caused the failure? (Who&When)

Who&When (`Kevin355/Who_and_When`, MIT; Zhang et al. 2025, arXiv:2505.00212) has 184 failed multi-agent runs with
human labels for the agent and the step that caused the failure. The engine does not predict a step by itself, so
an attribution rule was fixed before scoring (`frozen/whowhen_attribution_protocol.txt`): blame the earliest step
any pattern points at (a tool step is blamed on the message that requested it), and fall back to a fixed message
index when no pattern fires. Eight rule variants were compared on a dev half; the chosen one was scored once on the
frozen test half. The fixed-index and most-blamed-agent baselines were fit on the same dev half. The published
rows are quoted from the paper and cover all runs of each subset, so they are context, not a paired comparison.

<!-- table:attribution -->
Frozen test half: 63 AG2 runs, 29 hand-crafted Magentic-One runs.

| Method | AG2 agent | AG2 step | Hand-crafted agent | Hand-crafted step | Pooled agent | Pooled step |
|---|---|---|---|---|---|---|
| Engine (rule earliest/requester/positional, chosen on dev) | 47.6% [35.8, 59.7] (30/63) | 31.7% [21.6, 44.0] (20/63) | 34.5% [19.9, 52.7] (10/29) | 13.8% [5.5, 30.6] (4/29) | 43.5% [33.8, 53.7] (40/92) | 26.1% [18.2, 35.9] (24/92) |
| Fixed message index fit on dev (1 / 8) | 47.6% [35.8, 59.7] (30/63) | 30.2% [20.2, 42.4] (19/63) | 37.9% [22.7, 56.0] (11/29) | 17.2% [7.6, 34.5] (5/29) | 44.6% [34.8, 54.7] (41/92) | 26.1% [18.2, 35.9] (24/92) |
| Most-blamed agent on dev (verification_expert / websurfer) | 38.1% [27.1, 50.4] (24/63) | n/a | 48.3% [31.4, 65.6] (14/29) | n/a | 41.3% [31.8, 51.5] (38/92) | n/a |
| Random guess (expected) | 27.9% | 11.8% | 27.5% | 3.8% | 27.8% | 9.3% |
| Qwen2.5-7B-Instruct, all-at-once (this test half) | 42.9% [31.4, 55.1] (27/63) | 33.3% [22.9, 45.6] (21/63) | 55.2% [37.5, 71.6] (16/29) | 6.9% [1.9, 22.0] (2/29) | 46.7% [36.9, 56.9] (43/92) | 25.0% [17.3, 34.7] (23/92) |

**Published (Zhang et al. 2025, Table 1, GPT-4o, without ground truth, all runs of each subset)**

| Method | AG2 agent | AG2 step | Hand-crafted agent | Hand-crafted step |
|---|---|---|---|---|
| Random | 29.10% | 19.06% | 12.00% | 4.16% |
| All-at-Once (GPT-4o) | 51.12% | 13.53% | 53.44% | 3.51% |
| Step-by-Step (GPT-4o) | 26.02% | 15.31% | 32.75% | 8.77% |
| Binary Search (GPT-4o) | 30.11% | 16.59% | 36.21% | 6.90% |

Engine minus fixed index, pooled: step +0.0 pts [-5.4, 5.4], agent -1.1 pts [-7.6, 5.4]. For step accuracy, the engine is no better than the fixed-index baseline. For agent accuracy, the engine is no better than the fixed-index baseline.

On the 24 of 92 test runs where a pattern fired: engine step 5/24, fixed index step 5/24; engine agent 10/24, fixed index agent 11/24.
<!-- /table:attribution -->

The engine's step predictions add nothing over the fixed-index baseline: patterns fire on about a quarter of the
runs, and on those runs the engine's step is right no more often than the fixed index. An open 7B model reading the
whole run (Qwen2.5-7B-Instruct, an all-at-once prompt adapted from the paper (each message cut to 1,500 characters, plus one added line on step numbering), scored once on the same test half) does no better
on steps either, though it names the right agent a little more often; all three intervals overlap. Everything beats
a random guess because Who&When labels cluster at a few positions (often the second message of an AG2 run), which
also explains why a fixed index scores above the published LLM methods on step accuracy for the AG2 subset.

### 2. Does it flag failed runs and stay quiet on clean ones? (fresh MAD frameworks)

`mcemri/MAD` (CC-BY-4.0) labels multi-agent traces with the 14 MAST failure modes; the labels come from an LLM
judge, not people. This set uses the AG2 math-chat (GSM, Olympiad, MMLU) and MetaGPT (ProgramDev) traces, which no
earlier evaluation here had read. Failed means at least one MAST mode is marked; clean means none is. The ids and
sha256 of the test file were frozen (`frozen/mad_fresh_test.sha256.txt`) before the engine ran on it; converter
rules, step-count cut-offs and the "engine or length" rule were fixed on the dev file only. Per-framework rows are
the primary result, because pooling mixes two frameworks with very different clean rates.

<!-- table:fresh -->
| Framework | Method | Recall | False alarms | Recall minus false alarms |
|---|---|---|---|---|
| AG2 | Engine (any pattern) | 2.9% [1.2, 6.6] (5/172) | 0.0% [0.0, 2.0] (0/186) | +2.9 pts [0.6, 5.8] |
| AG2 | Step count > t (t fit on dev: 7) | 19.2% [14.0, 25.7] (33/172) | 2.7% [1.2, 6.1] (5/186) | +16.5 pts [10.4, 22.7] |
| AG2 | Engine or step count > t (t = 7) | 19.2% [14.0, 25.7] (33/172) | 2.7% [1.2, 6.1] (5/186) | +16.5 pts [10.4, 22.7] |
| MetaGPT | Engine (any pattern) | 1.2% [0.4, 3.5] (3/245) | 0.0% [0.0, 22.8] (0/13) | +1.2 pts [0.0, 2.9] |
| MetaGPT | Step count > t (t fit on dev: 6) | 0.0% [0.0, 1.5] (0/245) | 0.0% [0.0, 22.8] (0/13) | +0.0 pts [0.0, 0.0] |
| MetaGPT | Engine or step count > t (t = 6) | 1.2% [0.4, 3.5] (3/245) | 0.0% [0.0, 22.8] (0/13) | +1.2 pts [0.0, 2.9] |
| Pooled (mixes frameworks) | Engine (any pattern) | 1.9% [1.0, 3.7] (8/417) | 0.0% [0.0, 1.9] (0/199) | +1.9 pts [0.7, 3.4] |
| Pooled (mixes frameworks) | Step count > t (per-framework t) | 7.9% [5.7, 10.9] (33/417) | 2.5% [1.1, 5.7] (5/199) | +5.4 pts [2.0, 8.8] |
| Pooled (mixes frameworks) | Engine or step count > t (per-framework t) | 8.6% [6.3, 11.7] (36/417) | 2.5% [1.1, 5.7] (5/199) | +6.1 pts [2.7, 9.5] |

AG2: engine minus step count -13.6 pts [-19.3, -7.8]; engine-or-length minus step count +0.0 pts [0.0, 0.0]. Here, the engine is worse than the step-count baseline.

MetaGPT: engine minus step count +1.2 pts [0.0, 2.9]; engine-or-length minus step count +1.2 pts [0.0, 2.9]. Here, the engine is no better than the step-count baseline.

Pooled (mixes frameworks): engine minus step count -3.5 pts [-6.9, -0.1]; engine-or-length minus step count +0.7 pts [0.0, 1.4]. Here, the engine is worse than the step-count baseline.

Patterns that fired on the test set: INFINITE_LOOP 5, GOAL_DRIFT 3; conversion failures: 0.
<!-- /table:fresh -->

The engine almost never fires on these traces. It raises no false alarm on 199 clean traces, but it finds very few
failed runs, and on AG2 it is clearly below counting steps. MetaGPT logs record no tool calls and every MetaGPT trace
has at most 6 steps, so only the prompt-based detectors can fire there and the step-count baseline cannot work.

### 3. Earlier MAD Magentic-One check (tuned, not held out)

The 165 Magentic-One GAIA traces of MAD were split into halves by a hash of their id. The tool-loop rule was changed
after results on the test half had been committed, so that half shaped the current rule and these numbers are
tuned. The previous rule flagged a tool as looping whenever it was called 3+ times; the current rule needs the same
arguments or the same non-empty result.

<!-- table:magentic -->
Magentic-One test half of MAD (tuned: it shaped the current loop rule): 68 failed, 16 clean.

| Method | Recall | False alarms | Recall minus false alarms |
|---|---|---|---|
| Engine, previous loop rule (any tool name 3+ times) | 88.2% [78.5, 93.9] (60/68) | 37.5% [18.5, 61.4] (6/16) | +50.7 pts [24.6, 73.9] |
| Engine, current loop rule (same args or same result 3+ times) | 35.3% [25.0, 47.2] (24/68) | 0.0% [0.0, 19.4] (0/16) | +35.3 pts [23.5, 47.1] |
| Step-count baseline (more than 9 steps, cut-off fit on the dev half) | 92.6% [83.9, 96.8] (63/68) | 43.8% [23.1, 66.8] (7/16) | +48.9 pts [23.9, 73.9] |

Engine, previous loop rule (any tool name 3+ times) minus baseline: +1.8 pts [-8.8, 16.2]. The interval includes 0, so it does not beat the step-count baseline.

Engine, current loop rule (same args or same result 3+ times) minus baseline: -13.6 pts [-39.7, 14.0]. The interval includes 0, so it does not beat the step-count baseline.
<!-- /table:magentic -->

The bug fixes in this version (empty prompts, error results, input validation) change no prediction on any of the
349 Who&When and Magentic-One traces: `eval/results.json` was regenerated and matches the earlier file trace by trace.

### Reproduce

```bash
pip install -r requirements.lock.txt   # Python 3.11
bash eval/reproduce.sh                 # downloads pinned data, writes eval/*.json
python evaluation_tables.py            # rewrites the tables above from eval/*.json
```

Pinned revisions: `Kevin355/Who_and_When@59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c`,
`mcemri/MAD@95118ac951421753cf1deb87ddea3b01e693c41b`. The open-model judge row comes from
`eval/llm_judge.py` (Qwen2.5-7B-Instruct at a pinned revision, greedy decoding, prompt fixed in `frozen/` before
scoring), which needs a GPU (about 15 minutes on an A10G) and writes `eval/llm_judge_results.json`.

`eval/reproduce.sh` first checks the engine and scorer files against `eval/engine_manifest.sha256.txt`. Three of
them changed after the frozen test sets were scored: `app.py` (layout and wording only), `autopsy/patterns.py`
(the embedding revision pin) and `autopsy/report.py` (HTML escaping in `to_html`, which no scorer calls).
`frozen/2026-11-25_round3_engine_note.txt` states what changed for the first two and records a rerun
of all three scorers with the current files that reproduced `eval/*.json` byte for byte;
`frozen/2026-11-30_report_html_escape_note.txt` covers `autopsy/report.py`. The two frozen test data
files are not in the repository; the scorers rebuild them from the pinned datasets and refuse to score unless
their sha256 matches `frozen/`.

### Evaluation sets

| Set | Use | Status |
|---|---|---|
| Who&When test half (92 runs) | step attribution | held-out labels; the traces had been run through the engine before, and one exploration pass printed the overall label distribution before the split was frozen |
| Who&When dev half (92 runs) | rule choice, baseline fits | tuned |
| MAD AG2 + MetaGPT test (616 traces) | flagging | frozen-new, sha256 in `frozen/mad_fresh_test.sha256.txt` |
| MAD AG2 + MetaGPT dev (411 traces) | converter rules, cut-offs | tuned |
| MAD Magentic-One (165 traces) | flagging | tuned (both halves) |
| `real_traces.json` (5 runs) | regression tests | tuned: recording them exposed four engine bugs that were then fixed |
| Scripted examples (5 traces) | demo buttons | in-house, hand-written; the `GOAL_DRIFT` threshold 0.32 was set on them |

## Limits

- The engine is a set of hand-written rules (about 600 lines) plus an optional LLM narrator. It recognises the
  shapes it encodes and misses failures that do not match one; on the outside data above it does not beat simple
  baselines.
- It does not attribute a failure to a step by itself; the attribution rule above is a thin layer on top of the
  patterns' affected steps.
- Traces are limited to 100 steps in the app, because the execution graph image grows with the number of steps.
- Five example buttons load scripted traces written by hand: one healthy run, and four that each show one or two
  patterns. Five more, named "Real run", were recorded once on 2026-10-17 from a small tool-using agent
  (Qwen2.5-1.5B-Instruct with a lookup table, a calculator and an orders API whose first call times out) and are
  replayed from `real_traces.json`. The recording script is not in this repository, so they can be re-analysed but
  not regenerated.
- `UNRECOVERED_ERROR` also fires when an agent reasonably answers without an optional tool. A tool call with a
  missing or empty result counts as a recovery.
- Three calls of one tool that record no `args` count as the same arguments, so they raise `INFINITE_LOOP` even if
  their results differ.
- `GOAL_DRIFT` can fire on short prompts that are unrelated to each other. In the converted public traces each
  prompt is the whole conversation so far, and the embedding model reads only its start (mostly the task), so it
  almost never fires there.
- `TOKEN_EXPLOSION` and `COST_RUNAWAY` cannot fire on the public sets, which record no token counts.
- The embedding model is pinned to `Qdrant/all-MiniLM-L6-v2-onnx@d13954661f83248295ba75c1ed411eef3b7b936e`, the
  files fastembed 0.9.1 loads for `sentence-transformers/all-MiniLM-L6-v2`. If it cannot be loaded, `GOAL_DRIFT`
  falls back to a bag-of-words cosine in the app, and `eval/reproduce.sh` stops instead.

## Architecture

```mermaid
flowchart LR
    A[Agent trace JSON] --> B[ExecutionGraph<br/>networkx DAG]
    B --> C[FailurePatternDetector<br/>deterministic rules]
    C --> D[Patterns:<br/>loop / drift / cascade /<br/>token blowup / redundant call / cost runaway]
    B --> E[Execution graph image]
    D --> F[Post-mortem report]
    F -.optional.-> G[LLM root-cause<br/>HF Inference, falls back to template]
```

- Source: the Files tab of this Space
- Contact: github.com/shaikn6/agent-autopsy-demo
- License: MIT
