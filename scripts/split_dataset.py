"""Create chronological train/validation/locked-test partitions from a verified dataset."""

from __future__ import annotations

import argparse
import json

from forex_ai.data import (
    load_quotes,
    verify_dataset_manifest,
    write_chronological_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Verified source CSV/Parquet file")
    parser.add_argument("--manifest", required=True, help="Adjacent source manifest JSON")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--purge-bars", type=int, default=0)
    args = parser.parse_args()

    manifest = verify_dataset_manifest(args.data, args.manifest)
    frame = load_quotes(args.data)
    splits = write_chronological_splits(
        frame,
        args.output_dir,
        source_data_path=args.data,
        source_manifest_path=args.manifest,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        purge_bars=args.purge_bars,
    )
    result = {
        name: {
            "data": str(paths[0]),
            "manifest": str(paths[1]),
        }
        for name, paths in splits.items()
    }
    result["source_instrument"] = manifest["instrument"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
