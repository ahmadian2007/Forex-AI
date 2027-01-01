"""Audit a canonical CSV/Parquet quote dataset and its optional manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forex_ai.data import (
    load_quotes,
    quote_diagnostics,
    sha256_file,
    verify_dataset_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--require-manifest", action="store_true")
    parser.add_argument("--gap-threshold-seconds", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = args.dataset
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    manifest_path = args.manifest
    if manifest_path is None:
        candidate = dataset.with_suffix(dataset.suffix + ".manifest.json")
        if candidate.is_file():
            manifest_path = candidate
    if args.require_manifest and manifest_path is None:
        raise FileNotFoundError("a dataset provenance manifest is required")

    frame = load_quotes(dataset)
    report = {
        "schema_version": 1,
        "dataset": dataset.name,
        "dataset_sha256": sha256_file(dataset),
        "manifest_verified": False,
        "manifest": None,
        "diagnostics": quote_diagnostics(
            frame, gap_threshold_seconds=args.gap_threshold_seconds
        ),
        "quality_status": "verified" if manifest_path is not None else "unverified",
        "notes": [
            "Duplicate timestamps are reported, not automatically rejected; source row order is preserved.",
            "A checksum match proves file identity, not market-data accuracy or licensing rights.",
            "No rows are sorted, deduplicated, repaired, or removed by this audit.",
        ],
    }
    if manifest_path is not None:
        manifest = verify_dataset_manifest(dataset, manifest_path)
        report["manifest_verified"] = True
        report["manifest"] = {
            "provider": manifest.get("provider"),
            "instrument": manifest.get("instrument"),
            "source_reference": manifest.get("source_reference"),
            "row_count": manifest.get("row_count"),
            "sha256": manifest.get("sha256"),
            "license_notes": manifest.get("license_notes"),
        }
        if int(manifest.get("row_count", -1)) != len(frame):
            raise ValueError("manifest row_count does not match dataset")
        report["quality_status"] = "verified"

    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
