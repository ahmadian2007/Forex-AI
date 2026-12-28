"""Verify the machine-readable result of an MQL5 ONNX parity run."""

from __future__ import annotations

import argparse
import json

from forex_ai.mt5_onnx_parity import verify_mt5_onnx_parity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--result-csv", required=True)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--vectors-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = verify_mt5_onnx_parity(
        args.export_dir, args.result_csv, args.model_file,
        args.vectors_file, args.output,
    )
    print(json.dumps({"verification_report": str(output), "status": "passed"}, indent=2))


if __name__ == "__main__":
    main()
