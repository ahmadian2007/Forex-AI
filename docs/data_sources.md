# Market Data Source Assessment

Assessment date: 2026-12-28. This is a technical assessment, not legal advice. Tool licenses and underlying market-data rights are separate questions.

## Candidate comparison

| Source | Available detail | Timing / format | Access and caveats | Proposed role |
|---|---|---|---|---|
| Dukascopy via dukascopy-node | Tick-level bid, ask, and side volumes | Unix epoch milliseconds, UTC; CSV/JSON | Current downloader documentation lists v1.52.0 (MIT). The downloader is third-party and says it is not affiliated with Dukascopy. Dukascopy's official historical export documents a requester-pays S3 bucket. Review the specific data-use terms before using it commercially or redistributing it. | Local CSV importer implemented; candidate research source only after terms review. |
| HistData Generic ASCII | Tick records with bid, ask, volume; also M1 data | Timestamp string in fixed EST (UTC-5) without daylight-saving adjustment | The provider disclaims warranty/certification. Confirm current file coverage; some mirrored pages show old update dates. Do not interpret the timestamp as America/New_York with DST. | Local parser implemented; secondary cross-check only after freshness and usage terms are verified. |
| OANDA v20 | Historical pricing from 2005; bid/ask candle components and live pricing endpoints | UTC timestamps; candle granularity | Requires an eligible v20 account and API token. Historical candles and account-specific live pricing may differ. Access and terms depend on OANDA division and account eligibility. | Useful later for broker-aligned validation and practice-account integration if eligible. |
| MetaTrader 5 Python API | Broker-terminal historical ticks with bid, ask, last, flags; also bars | Python datetime inputs should be UTC; NumPy structured arrays returned | Requires a running MT5 terminal and broker-provided symbol history. Data quality and coverage are broker-specific. | Strong candidate for broker-specific cross-check and later integration if a suitable broker account is selected. |

## Technical recommendation

1. Start with a small EUR/USD tick sample from Dukascopy-node and validate the importer, quote ordering, gaps, spread distribution, and file provenance. The repository adapter reads local CSV exports only; it does not download data.
2. Before larger downloads or any commercial use, review the current underlying Dukascopy data terms and confirm that the intended research, storage, and model-training use is permitted. The MIT license applies to the downloader software, not automatically to market data.
3. Cross-check selected periods against a broker-specific source (MT5 or OANDA where eligible) before treating simulated fills as representative of an executable account.
4. Keep HistData as an optional second source. Its Generic ASCII tick format contains both bid and ask, but its fixed EST timestamps require a constant UTC-5 conversion, and its freshness must be confirmed from the actual downloaded files.
5. Never mix provider feeds without preserving source identity. Differences in quotes, spreads, liquidity, and timestamps are part of the experimental context.

## Implemented import contract

Both the Dukascopy-node and HistData Generic ASCII local CSV adapters are implemented. The Dukascopy-node adapter expects CSV columns:
- timestamp: integer Unix epoch milliseconds;
- bidPrice and askPrice;
- optional bidVolume and askVolume.

It converts epoch-millisecond timestamps to UTC and prices to canonical bid/ask columns. It does not sort, fill gaps, infer missing quotes, or repair crossed markets. Invalid order or prices are rejected by the common validator. The conversion writes a Parquet file and SHA-256 provenance manifest. The HistData adapter parses Generic ASCII tick records and applies the provider's fixed UTC-5 offset year-round (not daylight-saving-aware New York time).

## References

- [dukascopy-node download and tick-data documentation](https://www.dukascopy-node.app/downloading-tick-data)
- [dukascopy-node output formats](https://www.dukascopy-node.app/output-formats)
- [dukascopy-node changelog](https://www.dukascopy-node.app/changelog)
- [Dukascopy historical data export](https://wiki.dukascopy.com/en/development/data-export/)
- [Dukascopy terms of use](https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/)
- [HistData FAQ](https://www.histdata.com/f-a-q/)
- [HistData detailed data specification](https://www.histdata.com/f-a-q/data-files-detailed-specification/)
- [OANDA v20 API introduction](https://developer.oanda.com/rest-live-v20/introduction/)
- [OANDA pricing endpoints](https://developer.oanda.com/rest-live-v20/pricing-ep/)
- [MetaTrader 5 copy_ticks_range](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py)
