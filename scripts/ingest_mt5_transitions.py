"""Validate and register an MT5 EA transition log."""
from __future__ import annotations

import argparse
import json

from forex_ai.mt5_tester import ingest_transition_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--transitions", required=True)
    args = parser.parse_args()
    summary = ingest_transition_file(args.transitions, args.run_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
