# Automated EUR/USD tick acquisition

The `acquire-dukascopy-eurusd` GitHub Actions workflow downloads two-sided
EUR/USD ticks from Dukascopy using the pinned `dukascopy-node` downloader.
It converts each monthly download to canonical Parquet with SHA-256 provenance
and compares observed spread distributions against the committed WMMARKETS
demo reference export (`EURUSD@`, server `WMMarkets-Demo`).

## Acquired research dataset

The successful two-year acquisition for 2025-01-01 through 2027-01-01
produced 24 monthly Parquet shards containing 44,147,447 quote records.
The dataset is attached to the workflow run as a downloadable artifact, not
committed into Git history. GitHub Actions artifacts expire after 30 days;
download and retain a permitted research copy if longer retention is needed.

## Data integrity audit

Before publishing the acquisition artifacts, the workflow runs
`scripts/audit_sharded_dataset.py`. The audit verifies each shard's adjacent
manifest checksum and row count, validates canonical quote fields, checks
within-shard and cross-shard chronology, and reports spread summaries and
Saturday/Sunday record counts. It does not sort, deduplicate, resample,
forward-fill, or repair source quotes. Weekend timestamps and market-closure
gaps are reported, not automatically classified as corruption.

The reusable audit implementation is in `src/forex_ai/dataset_audit.py`;
unit tests cover successful multi-shard verification, missing manifests, and
overlapping shards.

## Broker spread comparison

The script never rewrites or calibrates Dukascopy prices to look like
WMMARKETS quotes. It reports feed differences and spread profiles only.
The current WMMARKETS sample covers only two days, so its broker spread profile
is provisional and is not sufficient for a robust two-year execution-cost
model. Any future broker-cost model must remain separately identified as an
estimated execution-cost layer, with uncertainty and stress scenarios.

## Data-use caution

The repository is public. Dataset artifacts may be accessible to people with
repository read access. The underlying Dukascopy data terms have not been
cleared for redistribution or commercial use. The MIT license of the
downloader does not license the underlying market data. Treat the current
artifact as internal research data only until the provider's terms are
reviewed.
