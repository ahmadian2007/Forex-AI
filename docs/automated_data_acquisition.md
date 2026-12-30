# Automated EUR/USD tick acquisition

The `acquire-dukascopy-eurusd` GitHub Actions workflow downloads two-sided
EUR/USD ticks from Dukascopy using the pinned `dukascopy-node` downloader.
It converts each download shard to canonical Parquet with SHA-256 provenance
and compares the observed spread distributions against the committed
WMMARKETS demo reference export (`EURUSD@`, server `WMMarkets-Demo`).

## First calibration run

A push to `foundation` that changes this workflow or its script automatically
runs the initial overlap period 2026-12-28 through 2026-12-29 UTC. The workflow
uploads only a compact JSON comparison report by default.

## Longer downloads

Use Actions -> acquire-dukascopy-eurusd -> Run workflow to select a UTC date
range. Data is downloaded in monthly shards to avoid a single enormous request.
Select `include_dataset` only when you deliberately want the raw CSV and
Parquet data attached to the run as a downloadable artifact.

**Important:** the repository is public. Dataset artifacts may be accessible
to people with repository read access; do not attach raw market data until
the underlying provider terms and redistribution permissions have been
reviewed. The MIT license of the downloader does not license the underlying
market data. Artifacts expire after 30 days. The initial report does not
contain raw tick rows.

## Data integrity

The script never rewrites or calibrates Dukascopy prices to look like
WMMARKETS quotes. It reports feed differences and spread profiles only.
Any future broker-cost model must remain separately identified as an
estimated execution-cost layer, with uncertainty and stress scenarios.
