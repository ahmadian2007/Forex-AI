"""Compute CSCV probability-of-backtest-overfitting from a walk-forward report."""

from __future__ import annotations

import argparse
import json

from forex_ai.pbo import analyze_walk_forward_pbo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-forward-report", required=True)
    parser.add_argument("--metric", default="sharpe_ratio")
    parser.add_argument("--direction", choices=["higher", "lower"], default="higher")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-splits", type=int, default=100_000)
    args = parser.parse_args()
    output = analyze_walk_forward_pbo(
        args.walk_forward_report, args.output,
        metric_name=args.metric, metric_direction=args.direction,
        max_splits=args.max_splits,
    )
    print(json.dumps({"pbo_report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
