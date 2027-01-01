"""CLI for auditing a multi-shard canonical quote dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forex_ai.dataset_audit import audit_shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing Parquet shards and adjacent manifests")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_shards(list(args.directory.glob("*.parquet")))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
