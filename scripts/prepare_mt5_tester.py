"""Prepare an isolated MT5 Strategy Tester run directory."""
from __future__ import annotations

import argparse

from forex_ai.mt5_tester import MT5TesterConfig, prepare_tester_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", default="M1")
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument("--deposit", type=float, default=10_000.0)
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--leverage", default="1:100")
    parser.add_argument("--lots", type=float, default=0.01)
    parser.add_argument("--output", default="runs/mt5")
    args = parser.parse_args()
    config = MT5TesterConfig(
        run_id=args.run_id, symbol=args.symbol, timeframe=args.timeframe,
        start_date=args.start, end_date=args.end, deposit=args.deposit,
        currency=args.currency, leverage=args.leverage, lots=args.lots,
    )
    folder = prepare_tester_run(config, args.output)
    print(f"Prepared MT5 tester run: {folder}")
    print("No Strategy Tester run has been launched.")


if __name__ == "__main__":
    main()
