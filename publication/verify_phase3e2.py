"""Check a public Phase 3E.2 checkout against the frozen inventory and redactions."""

import csv
from hashlib import sha256
import json
from pathlib import Path

from experiments.fp_certification.phase3e2.analysis.release import ARCHIVE, records


INVENTORY_SHA256 = "7295c1bd68f53028e0400899a5339b4dc6ce527c50af2facba353de150aad224"
REDACTIONS = Path(__file__).with_name("phase3e2-redactions.csv")


def public_inventory():
    raw = ARCHIVE.read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_SHA256:
        raise ValueError("Unexpected Phase 3E.2 inventory")
    expected = json.loads(raw)["objects"]
    with REDACTIONS.open(encoding="utf-8", newline="") as stream:
        changes = list(csv.DictReader(stream))
    if len(changes) != 17 or len({row["file"] for row in changes}) != 17:
        raise ValueError("Expected 17 distinct public records")
    for row in changes:
        name = row["file"]
        if expected[name] != [int(row["original_bytes"]), row["original_sha256"]]:
            raise ValueError(f"Original record disagrees with inventory: {name}")
        expected[name] = [int(row["public_bytes"]), row["public_sha256"]]
    return expected


def main():
    expected = public_inventory()
    actual = records()["objects"]
    differences = sorted(
        name for name in expected.keys() | actual.keys()
        if expected.get(name) != actual.get(name)
    )
    if differences:
        raise SystemExit(f"{len(differences)} unexpected differences: {differences[:20]}")
    print(f"Verified {len(expected)} files, including 17 redacted records.")


if __name__ == "__main__":
    main()
