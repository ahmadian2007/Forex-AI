"""Verify and ingest one completed MT5 Strategy Tester run."""
from __future__ import annotations

import argparse

from forex_ai.mt5_tester import (
    finalize_tester_run,
    ingest_deal_file,
    ingest_transition_file,
    verify_tester_completion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--report", required=True, help="Explicit path to the MT5 HTML tester report")
    parser.add_argument("--completion-marker", required=True, help="Copied EA completion JSON from tester agent files")
    parser.add_argument("--transitions", required=True, help="Copied EA transitions TSV")
    parser.add_argument("--deals", required=True, help="Copied EA deals TSV")
    args = parser.parse_args()

    verify_tester_completion(args.run_dir, args.report, args.completion_marker)
    ingest_transition_file(args.transitions, args.run_dir)
    ingest_deal_file(args.deals, args.run_dir)
    result = finalize_tester_run(args.run_dir)
    print(f"Finalized tester run {result['run_id']}: {result['transition_count']} transitions, {result['deal_count']} deals")


if __name__ == "__main__":
    main()
