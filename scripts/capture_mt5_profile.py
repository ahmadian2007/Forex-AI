"""Capture a sanitized MT5 account and exact-symbol execution profile."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from forex_ai.brokers.mt5 import MT5ReadOnlyClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="Exact Market Watch symbol, including broker suffix")
    parser.add_argument("--terminal", help="Optional path to terminal64.exe")
    parser.add_argument("--output", default="runs/mt5/broker_profile.json")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite broker profile: {output}")
    with MT5ReadOnlyClient(terminal_path=args.terminal) as client:
        profile = client.environment_profile(args.symbol)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\\n"
    output.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({"profile": str(output), "sha256": digest, "symbol": args.symbol}, indent=2))


if __name__ == "__main__":
    main()
