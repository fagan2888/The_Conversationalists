#!/usr/bin/env python3
"""Resolve upstream dataset revisions and optionally cache their source files."""

import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


# The WildChat commits come from the scan provenance recorded by notebook 1.2.1.
SOURCES = {
    "wildfeedback": {
        "repo_id": "microsoft/WildFeedback",
        "config": "sat_dsat_annotation",
        "split": "train",
        "default_revision": "8b1a3e530b949d6aacfad6ba8912e209a05bc846",
        "allow_patterns": ["README.md", "sat_dsat_annotation.json"],
    },
    "wildchat-1m": {
        "repo_id": "allenai/WildChat-1M",
        "config": "default",
        "split": "train",
        "default_revision": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
        "allow_patterns": ["README.md", "data/train-*.parquet"],
    },
    "wildchat-4.8m": {
        "repo_id": "allenai/WildChat-4.8M",
        "config": "default",
        "split": "train",
        "default_revision": "c827c6df8fcf008219ffaffa4d1dd77491099367",
        "allow_patterns": ["README.md", "data/train-*.parquet"],
    },
}
COMMIT = re.compile(r"[0-9a-f]{40}")


def read_lock(path):
    if not path.exists():
        return {"datasets": {}}

    lock = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict) or not isinstance(lock.get("datasets"), dict):
        raise ValueError("Expected a dataset lock with a 'datasets' mapping.")

    for repo_id, entry in lock["datasets"].items():
        revision = entry.get("revision") if isinstance(entry, dict) else None
        if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
            raise ValueError(f"Invalid commit SHA in lock for {repo_id}.")
    return lock


def write_lock(path, lock):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        temp_path = Path(output.name)

    try:
        text = json.dumps(lock, indent=2, sort_keys=True) + "\n"
        temp_path.write_text(text, encoding="utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument(
        "--revision",
        help="Override the locked or default Hub branch, tag, or commit.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Cache source files. WildChat downloads can be large.",
    )
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    try:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        parser.exit(1, "Install the dependencies in requirements-reproduce.txt.\n")

    source = SOURCES[args.dataset]
    repo_id = source["repo_id"]

    try:
        lock = read_lock(args.lock)
        locked = lock["datasets"].get(repo_id, {}).get("revision")
        requested = args.revision or locked or source["default_revision"]
        info = HfApi().dataset_info(repo_id=repo_id, revision=requested)
        revision = info.sha
        if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
            raise ValueError(f"The Hub did not return a commit SHA for {repo_id}.")
        if COMMIT.fullmatch(requested) and revision != requested:
            raise ValueError(f"The Hub resolved {repo_id} to a different commit.")

        if args.download:
            cached = snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=source["allow_patterns"],
            )
            print(f"Cached snapshot: {cached}")

        lock["datasets"][repo_id] = {
            "revision": revision,
            "config": source["config"],
            "split": source["split"],
        }
        write_lock(args.lock, lock)
    except HfHubHTTPError as exc:
        # Avoid displaying response URLs or request details from authenticated calls.
        status = getattr(exc.response, "status_code", "unknown")
        parser.exit(1, f"Hugging Face request for {repo_id} failed (HTTP {status}).\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not prepare dataset access: {exc}\n")

    print(f"Locked {repo_id} at {revision} in {args.lock}")


if __name__ == "__main__":
    main()
