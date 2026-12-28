"""Prepare ONNX parity artifacts in a local MetaTrader 5 terminal data folder."""

from __future__ import annotations

import argparse
import json

from forex_ai.mt5_onnx_parity import prepare_mt5_onnx_parity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--terminal-data-dir", required=True)
    parser.add_argument("--run-id", default="onnx-parity")
    args = parser.parse_args()
    output = prepare_mt5_onnx_parity(
        args.export_dir, args.terminal_data_dir, run_id=args.run_id,
    )
    print(json.dumps({"preparation_manifest": str(output), "launch_performed": False}, indent=2))


if __name__ == "__main__":
    main()
