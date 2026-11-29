#!/usr/bin/env bash
# Run from the repo root after pip install -r requirements.lock.txt (or eval/requirements-eval.txt).
set -euo pipefail

python - <<'PYTHON'
import hashlib
from pathlib import Path

# Check the engine before downloading data or scoring.
manifest = Path("eval/engine_manifest.sha256.txt")
lines = manifest.read_text().splitlines()
if not lines:
    raise SystemExit(f"Empty engine manifest: {manifest}")
mismatches = []
for line in lines:
    expected, filename = line.split("  ", 1)
    path = Path(filename)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        mismatches.append(filename)
if mismatches:
    raise SystemExit("Engine manifest mismatch: " + ", ".join(mismatches))
PYTHON

data_dir="${DATA_DIR:-data}"
unset HF_HUB_OFFLINE

python -c '
import sys
from huggingface_hub import hf_hub_download

data_dir = sys.argv[1]
for filename in ("Algorithm-Generated.parquet", "Hand-Crafted.parquet"):
    hf_hub_download("Kevin355/Who_and_When", filename, repo_type="dataset",
                    revision="59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c",
                    local_dir=f"{data_dir}/whowhen")
hf_hub_download("mcemri/MAD", "MAD_full_dataset.json", repo_type="dataset",
                revision="95118ac951421753cf1deb87ddea3b01e693c41b",
                local_dir=f"{data_dir}/mad")
' "$data_dir"

python -c 'import sys; from autopsy import patterns; sys.exit("Pinned embedding model unavailable" if patterns._get_embedder() is None else 0)'

python eval/run_eval.py --whowhen-dir "$data_dir/whowhen" \
    --mad-json "$data_dir/mad/MAD_full_dataset.json" --out eval/results.json "$@"

# Fresh AG2/MetaGPT split of MAD; the test file must match frozen/mad_fresh_test.sha256.txt.
python eval/splits.py --mad-json "$data_dir/mad/MAD_full_dataset.json" --out-dir "$data_dir/fresh"
# The two frozen test data files are absent from this repo. After download,
# eval/attribution.py and eval/fresh_eval.py check their sha256 against frozen/
# and refuse to score on a mismatch.
python eval/attribution.py --whowhen-dir "$data_dir/whowhen" --out eval/attribution_results.json
python eval/fresh_eval.py --fresh-dir "$data_dir/fresh" --out eval/fresh_results.json
