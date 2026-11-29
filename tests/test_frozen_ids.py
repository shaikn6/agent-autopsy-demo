import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_id_lists_match_recorded_hashes_and_counts():
    records = []
    for manifest in sorted((ROOT / "frozen").glob("*.sha256.txt")):
        records.extend(re.findall(
            r"^ids: (frozen/[^\n]+) \((\d+) ids, sha256 ([0-9a-f]{64})\)$",
            manifest.read_text(),
            re.MULTILINE,
        ))

    assert len(records) >= 2
    for filename, count, expected in records:
        data = (ROOT / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, filename
        assert sum(bool(line.strip()) for line in data.splitlines()) == int(count), filename
