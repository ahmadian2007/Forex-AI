"""Prepare an isolated MT5 Strategy Tester run directory."""
from __future__ import annotations

import argparse

from forex_ai.mt5_tester import MT5TesterConfig, prepare_tester_run, run_terminal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", default="M1")
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument("--deposit", type=float, required=True)
    parser.add_argument("--currency", required=True)
    parser.add_argument("--leverage", required=True)
    parser.add_argument("--lots", type=float, default=0.01)
    parser.add_argument("--magic", type=int, default=62026001)
    parser.add_argument("--expected-server", default="WMMarkets-Demo")
    parser.add_argument("--broker-profile", help="Sanitized profile from capture_mt5_profile.py")
    parser.add_argument("--output", default="runs/mt5")
    parser.add_argument("--launch", action="store_true", help="install the .set file and launch MT5")
    parser.add_argument("--terminal", help="path to terminal64.exe; required with --launch")
    parser.add_argument("--tester-profile-dir", help="terminal MQL5/Profiles/Tester folder; required with --launch")
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.launch and not args.broker_profile:\n        parser.error("--launch requires a fresh --broker-profile captured from the connected demo terminal")\n    if args.launch and (not args.terminal or not args.tester_profile_dir):
        parser.error("--launch requires --terminal and --tester-profile-dir")
    if not args.launch and (args.terminal or args.tester_profile_dir):
        parser.error("--terminal and --tester-profile-dir require --launch")
    config = MT5TesterConfig(
        run_id=args.run_id, symbol=args.symbol, timeframe=args.timeframe,
        start_date=args.start, end_date=args.end, deposit=args.deposit,
        currency=args.currency, leverage=args.leverage, lots=args.lots, magic=args.magic,
        expected_server=args.expected_server,
    )
    folder = prepare_tester_run(config, args.output, broker_profile_path=args.broker_profile)
    print(f"Prepared MT5 tester run: {folder}")
    if args.launch:
        return_code = run_terminal(args.terminal, folder, args.tester_profile_dir,
                                   timeout_seconds=args.timeout_seconds)
        print(f"MT5 terminal exited with code {return_code}")
    else:
        print("No Strategy Tester run has been launched.")


if __name__ == "__main__":
    main()
