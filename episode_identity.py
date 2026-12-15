"""Persist episode identity and reject recorded duplicate uploads."""

import argparse
import os
from pathlib import Path
import re
import secrets

import requests


def initialize(directory: Path, recovery_run_id: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "episode_id.txt"
    if path.exists():
        value = path.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"(?:[0-9a-f]{32}|legacy-[0-9]+)", value):
            raise ValueError("Invalid episode identity.")
        return value
    # Older packages lack a stable lineage identifier; never silently treat them
    # as safe to publish, because old receipts may be keyed by another run ID.
    value = f"legacy-{recovery_run_id}" if recovery_run_id else secrets.token_hex(16)
    path.write_text(value + "\n", encoding="ascii")
    return value


def read_id(directory: Path) -> str:
    value = (directory / "episode_id.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Package lacks a publishable stable episode ID; inspect legacy uploads manually.")
    return value


def check_receipts(directory: Path, repository: str, token: str) -> str:
    episode_id = read_id(directory)
    if not token or not re.fullmatch(r"[^/]+/[^/]+", repository):
        raise ValueError("GitHub repository and token are required to check upload receipts.")
    for prefix in ("youtube-publication", "youtube-attempt"):
        response = requests.get(
            f"https://api.github.com/repos/{repository}/actions/artifacts",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            params={"name": f"{prefix}-{episode_id}", "per_page": 1},
            timeout=(15, 30),
        )
        response.raise_for_status()
        if response.json()["total_count"]:
            raise RuntimeError("An upload receipt or attempt exists for this episode; inspect the channel before any retry.")
    return episode_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("initialize", "check"))
    parser.add_argument("--directory", type=Path, default=Path("moral_package"))
    args = parser.parse_args()
    if args.operation == "initialize":
        value = initialize(args.directory, os.getenv("RECOVERY_RUN_ID", ""))
    else:
        value = check_receipts(args.directory, os.environ["GITHUB_REPOSITORY"], os.environ["GH_TOKEN"])
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(f"episode_id={value}\n")
    print(f"Episode identity: {value}")


if __name__ == "__main__":
    main()
