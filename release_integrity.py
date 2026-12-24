"""Integrity verification for the NeuroSight v1.0 public release."""

import csv
import hashlib
from pathlib import Path

ORIGINAL_LEDGER_SHA = (
    "6ee3167166ac11da49e436d694647724a1c269ff4354ded66b9341bd6ea5257e"
)

RELEASE_LEDGER_SHA = (
    "b297990788513fae36738d07c66551ab2f33841e5a23444c4b40163e2f718dcf"
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_release(root, protocol):
    root = Path(root).resolve()

    if protocol["prior_model_ledger_sha256"] != ORIGINAL_LEDGER_SHA:
        raise ValueError("Original ledger provenance mismatch")

    ledger = root / "option_b_models" / "release_model_sha256.csv"

    if sha(ledger) != RELEASE_LEDGER_SHA:
        raise ValueError("Release ledger integrity check failed")

    with ledger.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 14:
        raise ValueError("Unexpected number of ledger entries")

    verified = {}

    for row in rows:
        relative = row["Path"]
        expected = row["Hash"].lower()
        path = (root / relative).resolve()

        if row["Algorithm"] != "SHA256":
            raise ValueError("Unexpected checksum algorithm")

        if not path.is_relative_to(root):
            raise ValueError("Invalid artifact path")

        if relative in verified:
            raise ValueError("Duplicate ledger entry")

        if sha(path) != expected:
            raise ValueError(f"Artifact integrity failed: {relative}")

        verified[relative] = expected

    for relative, expected in protocol["model_hashes"].items():
        if verified.get(relative) != expected.lower():
            raise ValueError(f"Frozen model mismatch: {relative}")

    return {
        "status": "PASS",
        "verified_files": len(verified)
    }
