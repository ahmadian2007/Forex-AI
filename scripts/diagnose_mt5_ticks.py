"""Generate a JSON quality report for a raw MT5 tick CSV."""
from __future__ import annotations
import argparse, json
from forex_ai.tick_diagnostics import diagnose_mt5_tick_csv

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw ForexAI_TickExport CSV")
    parser.add_argument("--output", required=True, help="Destination JSON report")
    parser.add_argument("--pip-size", type=float, default=0.0001)
    parser.add_argument("--wide-spread-pips", type=float, default=5.0)
    parser.add_argument("--gap-warning-seconds", type=float, default=60.0)
    args = parser.parse_args()
    report = diagnose_mt5_tick_csv(args.input, args.output, pip_size=args.pip_size,
        wide_spread_pips=args.wide_spread_pips, gap_warning_seconds=args.gap_warning_seconds)
    print(json.dumps({"report": args.output, "record_count": report["record_count"],
        "first_utc": report["timestamp"]["first_utc"], "last_utc": report["timestamp"]["last_utc"],
        "wide_spread_rows": report["quotes"]["spread_pips"]["rows_over_warning_threshold"],
        "out_of_order_pairs": report["timestamp"]["out_of_order_adjacent_pairs"]}, indent=2))

if __name__ == "__main__":
    main()
