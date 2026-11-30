#!/usr/bin/env python3
"""Compare stored-file entries in a Deepnote ZIP with the data manifest."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def main():
    """Check file coverage and sizes without extracting the ZIP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV inventory with deepnote_path and bytes columns.",
    )
    parser.add_argument(
        "--prefix", default="", help="Optional directory inside the ZIP."
    )
    args = parser.parse_args()
    prefix = args.prefix.strip("/") + "/" if args.prefix.strip("/") else ""

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        prefix + row["deepnote_path"]: int(row["bytes"]) for row in rows
    }
    if not expected or len(expected) != len(rows):
        parser.error("The manifest is empty or contains duplicate paths.")

    with ZipFile(args.archive) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        counts = Counter(member.filename for member in members)
        actual = {member.filename: member.file_size for member in members}

    missing = sorted(expected.keys() - actual.keys())
    mismatched = sorted(
        name
        for name in expected.keys() & actual.keys()
        if expected[name] != actual[name]
    )
    duplicates = sorted(
        name for name, count in counts.items() if count > 1 and name in expected
    )
    print(f"Expected stored files: {len(expected):,}")
    print(f"Matching paths: {len(expected) - len(missing):,}")
    print(f"Additional ZIP files (may include notebooks): "
          f"{len(actual.keys() - expected.keys()):,}")
    for label, names in (
        ("Missing paths", missing),
        ("Size mismatches", mismatched),
        ("Duplicate entries for expected paths", duplicates),
    ):
        print(f"{label}: {len(names):,}")
        for name in names[:15]:
            print(f"  {name!r}")
        if len(names) > 15:
            print(f"  ... plus {len(names) - 15:,} more")
    return int(bool(missing or mismatched or duplicates))


if __name__ == "__main__":
    raise SystemExit(main())
