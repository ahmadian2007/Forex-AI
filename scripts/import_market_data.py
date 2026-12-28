"""Import local provider-exported tick CSV into canonical Parquet + manifest."""

from __future__ import annotations

import argparse
import json

from forex_ai.providers.dukascopy_node import convert_dukascopy_node_csv
from forex_ai.providers.histdata import convert_histdata_tick_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["dukascopy-node", "histdata"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--instrument", required=True)
    parser.add_argument(
        "--license-notes", required=True,
        help="Record the actual data-use terms and restrictions for this download.",
    )
    parser.add_argument("--histdata-has-header", action="store_true")
    args = parser.parse_args()

    if args.provider == "dukascopy-node":
        manifest = convert_dukascopy_node_csv(
            args.input, args.output, instrument=args.instrument,
            license_notes=args.license_notes,
        )
    else:
        manifest = convert_histdata_tick_csv(
            args.input, args.output, instrument=args.instrument,
            license_notes=args.license_notes,
            has_header=args.histdata_has_header,
        )
    print(json.dumps({"parquet": args.output, "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
