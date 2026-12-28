"""Export auditable read-only MT5 tick history for an exact broker symbol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forex_ai.brokers.mt5 import MT5ReadOnlyClient
from forex_ai.mt5_export import export_mt5_quote_history, parse_utc_datetime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="Exact Market Watch symbol, including suffix")
    parser.add_argument("--start", required=True, help="ISO-8601 timestamp with timezone")
    parser.add_argument("--end", required=True, help="ISO-8601 timestamp with timezone")
    parser.add_argument("--license-notes", required=True, help="Record the broker/provider data-use terms reviewed")
    parser.add_argument("--expected-server", default="WMMarkets-Demo")
    parser.add_argument("--terminal", help="Optional path to terminal64.exe")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    start = parse_utc_datetime(args.start, "start")
    end = parse_utc_datetime(args.end, "end")
    with MT5ReadOnlyClient(terminal_path=args.terminal) as client:
        manifest = export_mt5_quote_history(
            client, symbol=args.symbol, start=start, end=end,
            output_dir=args.output_dir, license_notes=args.license_notes,
            expected_server=args.expected_server,
        )
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    print(json.dumps({"manifest": str(manifest), **payload}, indent=2))


if __name__ == "__main__":
    main()
