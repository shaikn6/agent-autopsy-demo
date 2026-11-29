"""Frozen message-to-trace mapping for offline evaluation.

1. Task (AG2: first message; Magentic: human/user) becomes DECISION with
   description 'Goal: ' + task[:500], and starts the transcript.
2. Computer_terminal, ComputerTerminal, WebSurfer, FileSurfer become TOOL_CALL:
   tool_name is the exact speaker, args.request is the immediately preceding
   kept content[:2000], result is content[:2000].
3. Immediately after that call emit ERROR (first line[:300]) only for executor
   nonzero 'exitcode: N' / 'exit code: N' or 'exited with an error', or WebSurfer
   whose first line starts 'Web surfing error'. No other free-text errors.
4. Orchestrator (termination condition) becomes DECISION, content[:500].
5. All other speakers become LLM_CALL, model unknown, prompt all previously
   kept messages '[speaker] content' joined by newline, response full content.
   Never infer tokens, context_window, or latency.
6. Append every kept message, including tool results, to the transcript.

Drop AG2 Computer_terminal 'There is no code from the last', handcrafted
Orchestrator (thought) 'Next speaker ', and MAD ComputerTerminal 'No code
blocks found in the thread' messages entirely. MAD headers delimit messages;
discard preamble and trailing SCENARIO.PY / RUN.SH runner lines.
Deduplicate MAD Magentic trajectories by exact text, keeping the first row.

Every step carries `source_index`, the index of the message it came from (an ERROR step points at its tool
message), so step-level attribution can be scored against Who&When's `mistake_step`. The replay ignores it.

The fresh AG2/MetaGPT set (`mad_fresh_traces`) reuses rules 1-6 with two framework parsers, fixed from dev
traces only before any scorer ran on the test file:
- AG2 math chats are stored either as YAML-like blocks (content / role / name) or as concatenated Python dict
  literals. A message is a code-execution result (TOOL_CALL, tool_name 'python') when it is a later
  'mathproxyagent' message or its content starts with 'exitcode:'; ERROR follows it for a nonzero exit code or
  content starting 'Error:' or containing 'Traceback (most recent call last)'.
- MetaGPT logs: the Human requirement is the goal; each 'NEW MESSAGES' block is one message by its first
  speaker. MetaGPT records no tool calls, so every agent message is an LLM_CALL.
"""

import ast
import json
import re

TOOLS = {"Computer_terminal", "ComputerTerminal", "WebSurfer", "FileSurfer"}
EXECUTORS = {"Computer_terminal", "ComputerTerminal"}
CODES = tuple(f"{a}.{b}" for a, count in ((1, 5), (2, 6), (3, 3)) for b in range(1, count + 1))
HEADER = re.compile(r"^-{5,} (.+?) -{5,}\s*$", re.MULTILINE)


def _steps(messages, ag2=False, tool=None, failed_tool=None):
    steps, transcript = [], []
    previous = ""
    for index, (speaker, content) in enumerate(messages):
        start = len(steps)
        if ((speaker == "Computer_terminal" and content.startswith("There is no code from the last"))
                or (speaker == "Orchestrator (thought)" and content.startswith("Next speaker "))
                or (speaker == "ComputerTerminal" and content.startswith("No code blocks found in the thread"))):
            continue
        if (ag2 and index == 0) or speaker in {"human", "user"}:
            steps.append({"type": "DECISION", "description": "Goal: " + content[:500]})
        elif (tool(index, speaker, content) if tool else speaker in TOOLS):
            steps.append({"type": "TOOL_CALL", "tool_name": "python" if tool else speaker,
                          "args": {"request": previous[:2000]}, "result": content[:2000]})
            first = content.splitlines()[0] if content else ""
            failed = speaker in EXECUTORS and (
                "exited with an error" in content or any(
                    int(code) != 0 for code in re.findall(r"exit(?:code| code):\s*(-?\d+)", content)))
            if failed_tool:
                failed = failed_tool(content)
            if failed or (speaker == "WebSurfer" and first.startswith("Web surfing error")):
                steps.append({"type": "ERROR", "error": first[:300]})
        elif speaker == "Orchestrator (termination condition)":
            steps.append({"type": "DECISION", "description": content[:500]})
        else:
            steps.append({"type": "LLM_CALL", "model": "unknown",
                          "prompt": "\n".join(transcript), "response": content})
        for step in steps[start:]:
            step["source_index"] = index
        transcript.append(f"[{speaker}] {content}")
        previous = content
    return steps


def whowhen_traces(parquet_path, subset_name):
    import pandas as pd

    ag2 = subset_name == "Algorithm-Generated"
    dataset = "whowhen-ag2" if ag2 else "whowhen-handcrafted"
    for index, row in pd.read_parquet(parquet_path).iterrows():
        ident = f"{subset_name}:{row['question_ID']}:{index}"
        messages = [(str((msg.get("name") or msg["role"]) if ag2 else msg["role"]),
                     str(msg["content"])) for msg in row["history"]]
        yield {"id": ident, "dataset": dataset,
               "labels": {"failed": True, "mistake_agent": row["mistake_agent"],
                          "mistake_step": row["mistake_step"]},
               "trace": {"name": ident, "steps": _steps(messages, ag2)}}


def _mad_messages(log):
    headers = list(HEADER.finditer(log))
    for i, header in enumerate(headers):
        body = log[header.end():headers[i + 1].start() if i + 1 < len(headers) else len(log)].strip()
        lines = body.splitlines()
        while lines and (not lines[-1].strip() or lines[-1].startswith(("SCENARIO.PY", "RUN.SH"))):
            lines.pop()
        yield header.group(1), "\n".join(lines)


def mad_magentic_traces(json_path):
    with open(json_path) as source:
        rows = json.load(source)
    seen = set()
    for index, row in enumerate(rows):
        if row["mas_name"] != "Magentic":
            continue
        trajectory = row["trace"]["trajectory"]
        if trajectory in seen:
            continue
        seen.add(trajectory)
        ident = f"mad-magentic:{row['trace_id']}:{index}"
        mast = row["mast_annotation"]
        yield {"id": ident, "dataset": "mad-magentic",
               "labels": {"mast": mast, "clean": all(mast.get(c) == 0 for c in CODES),
                          "has_null": any(mast.get(c) is None for c in CODES)},
               "trace": {"name": ident, "steps": _steps(_mad_messages(row["trace"]["trajectory"]))}}


def mad_magentic_duplicates(json_path):
    with open(json_path) as source:
        rows = json.load(source)
    seen, pairs = {}, []
    for row in rows:
        if row["mas_name"] != "Magentic":
            continue
        trajectory = row["trace"]["trajectory"]
        mast = row["mast_annotation"]
        if trajectory in seen:
            pairs.append((seen[trajectory], mast))
        else:
            seen[trajectory] = mast
    return pairs


_AG2_YAML_MESSAGE = re.compile(r"^ {6}content:(.*?)^ {6}role: .*?$\n^ {6}name: (.+?)$", re.S | re.M)


def _ag2_messages(trajectory):
    text = trajectory.strip()
    if text.startswith("{'content'"):
        for chunk in re.split(r"(?=\{'content': )", text):
            if chunk.strip():
                message = ast.literal_eval(chunk.strip())
                content = message["content"]
                yield str(message["name"]), "\n".join(content) if isinstance(content, list) else str(content)
        return
    body = trajectory.split("\ntrajectory:\n", 1)[1]
    for match in _AG2_YAML_MESSAGE.finditer(body):
        lines = [line[12:] if line.startswith(" " * 12) else line.strip()
                 for line in match.group(1).splitlines()]
        yield match.group(2).strip(), "\n".join(lines).strip()


def _ag2_tool(index, speaker, content):
    return (speaker == "mathproxyagent" and index > 0) or content.startswith("exitcode:")


def _ag2_failed(content):
    return (content.startswith("Error:") or "Traceback (most recent call last)" in content
            or any(int(code) != 0 for code in re.findall(r"^exitcode:\s*(-?\d+)", content)))


def _metagpt_messages(trajectory):
    for block in re.split(r"\n-{20,}\n", trajectory):
        if "FROM: Human" in block and "CONTENT:" in block:
            yield "Human", block.split("CONTENT:", 1)[1].strip()
            continue
        match = re.search(r"NEW MESSAGES:\n\n(\w+):(.*)", block, re.S)
        if match:
            yield match.group(1), match.group(2).strip()


def mad_fresh_labels(row):
    mast = row["mast_annotation"]
    return {"mast": mast, "clean": all(mast.get(c) == 0 for c in CODES),
            "has_null": any(mast.get(c) is None for c in CODES)}


def mad_fresh_trace(row):
    """Convert one AG2/MetaGPT row written by eval/splits.py into a trace."""
    if row["mas_name"] == "AG2":
        steps = _steps(list(_ag2_messages(row["trajectory"])), ag2=True, tool=_ag2_tool, failed_tool=_ag2_failed)
    else:
        steps = _steps([("human" if s == "Human" else s, c) for s, c in _metagpt_messages(row["trajectory"])])
    return {"name": row["id"], "steps": steps}


def mad_fresh_traces(jsonl_path):
    """Yield the AG2/MetaGPT rows written by eval/splits.py as traces with MAST labels."""
    with open(jsonl_path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            yield {"id": row["id"], "dataset": f"mad-fresh-{row['mas_name']}",
                   "labels": mad_fresh_labels(row), "trace": mad_fresh_trace(row)}
