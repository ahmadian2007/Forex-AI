# Quote dataset audit

Run a non-destructive audit against a canonical CSV or Parquet dataset:

```bash
python scripts/audit_quote_dataset.py data/acquired/dukascopy/parquet/your-shard.parquet --require-manifest --gap-threshold-seconds 60 --output diagnostics/your-shard-audit.json
```

The command validates the canonical quote schema and timestamp ordering, reports
coverage, duplicate timestamps, time gaps, spread statistics and UTC session
counts, and verifies the adjacent provenance manifest when present. It does not
sort, deduplicate, forward-fill, repair or discard records.

Duplicate timestamps are not automatically treated as corruption: multiple
ticks can legitimately share a millisecond, and original source order is
preserved. A verified SHA-256 and matching row count establish file identity,
not the accuracy of the provider's prices or permission to redistribute them.

Use this audit before splitting a newly acquired shard or making it eligible
for model training. A report marked `unverified` means there was no manifest;
for reproducible training datasets, require the manifest and verify the
provider, instrument, source reference and licensing notes as a separate review.
