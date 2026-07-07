#!/usr/bin/env python
"""Verify release files against MANIFEST.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify release file sizes and SHA-256 digests.")
    parser.add_argument("--manifest", default="MANIFEST.csv", help="Release manifest path.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest_path = (root / args.manifest).resolve() if not Path(args.manifest).is_absolute() else Path(args.manifest)
    failures: list[str] = []
    checked = 0
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rel_path = row["release_path"]
            path = root / rel_path
            if not path.exists():
                failures.append(f"missing: {rel_path}")
                continue
            size = path.stat().st_size
            expected_size = int(row["size_bytes"])
            if size != expected_size:
                failures.append(f"size mismatch: {rel_path}")
                continue
            digest = sha256_file(path)
            if digest != row["sha256"]:
                failures.append(f"sha256 mismatch: {rel_path}")
                continue
            checked += 1

    print(f"checked={checked}")
    print(f"failures={len(failures)}")
    for failure in failures[:20]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
