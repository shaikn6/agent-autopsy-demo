import ast
import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCORING_APP = ROOT / "frozen" / "app_at_scoring.py.txt"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_engine_manifest_matches_current_files():
    manifest = ROOT / "eval" / "engine_manifest.sha256.txt"
    lines = manifest.read_text().splitlines()
    assert lines
    for line in lines:
        expected, filename = line.split("  ", 1)
        assert _sha256(ROOT / filename) == expected, filename


def test_only_documented_files_differ_from_scoring_time():
    manifest = ROOT / "frozen" / "dev_choices_and_engine.sha256.txt"
    _, scoring_files = manifest.read_text().split("engine and scorer files at scoring time", 1)
    records = re.findall(r"^  ([0-9a-f]{64})  (.+)$", scoring_files, re.MULTILINE)
    mismatches = {
        filename for expected, filename in records if _sha256(ROOT / filename) != expected
    }
    assert mismatches == {"app.py", "autopsy/patterns.py", "autopsy/report.py"}


def test_scoring_app_matches_recorded_hash():
    assert _sha256(SCORING_APP) == "56230f3e347cf6524af4dfd4281156fd420f7c0b561ca778ebbc60a4c0fd3bfb"


def _top_level_definitions(source):
    definitions = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [
                name.id for target in targets for name in ast.walk(target)
                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
            ]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        else:
            continue
        definitions.update(dict.fromkeys(names, node))
    return definitions


def _replay_sources(source, definitions):
    # Follow references so changes outside replay_trace cannot silently alter scoring.
    pending = ["replay_trace"]
    sources = {}
    while pending:
        name = pending.pop()
        if name in sources:
            continue
        node = definitions[name]
        sources[name] = ast.get_source_segment(source, node)
        pending.extend(
            ref.id for ref in ast.walk(node)
            if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load)
            and ref.id in definitions
        )
    return sources


def test_replay_trace_matches_scoring_app():
    current = (ROOT / "app.py").read_text()
    scoring = SCORING_APP.read_text()
    current_defs = _top_level_definitions(current)
    scoring_defs = _top_level_definitions(scoring)
    assert _replay_sources(current, current_defs) == _replay_sources(scoring, scoring_defs)
    assert ast.get_source_segment(current, current_defs["MAX_STEPS"].value) == (
        ast.get_source_segment(scoring, scoring_defs["MAX_STEPS"].value)
    )
