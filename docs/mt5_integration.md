# MetaTrader 5 integration

## Scope of the first increment

The first connector is deliberately **read-only**. It supports:
- connecting to an installed MT5 desktop terminal that the operator has already logged in to;
- reading account information and symbol specifications;
- retrieving the latest tick snapshot and historical ticks/OHLC rates over an explicit UTC-aware interval;
- converting tick data to the canonical bid/ask quote schema with strict validation.

It does not place, modify, or close orders; it does not enable a live AI strategy; and it does not store account credentials.

## Installation and terminal requirements

On Windows, install the optional dependency:

```bash
pip install -e ".[mt5,test]"
```

Install MetaTrader 5 from the broker/MetaQuotes distribution and log in through the desktop terminal. Run the Python process on the same Windows machine. If multiple terminals are installed, pass the exact terminal executable path. The Python package and terminal architecture/version compatibility must be checked on the target machine.

The connector is optional and is not imported by the core research package. CI tests inject a fake MT5 API and therefore do not need a terminal or broker account.

## Example

```python
from datetime import datetime, timezone

from forex_ai.brokers.mt5 import MT5ReadOnlyClient

start = datetime(2024, 1, 1, tzinfo=timezone.utc)
end = datetime(2024, 1, 2, tzinfo=timezone.utc)

with MT5ReadOnlyClient(terminal_path=r"C:\Program Files\Broker MT5\terminal64.exe") as mt5:
    account = mt5.account_info()
    symbol = mt5.symbol_info("EURUSD")
    latest = mt5.latest_tick("EURUSD")
    ticks = mt5.ticks_range("EURUSD", start, end)
    quotes = mt5.quotes_from_ticks(ticks)

print(account.get("currency"), account.get("balance"))
print(symbol)
print(latest)
print(quotes.head())
```

To retrieve OHLC bars, use `rates_range(symbol, timeframe, start, end)`. The timeframe integer is supplied by the MT5 API (for example, `MetaTrader5.TIMEFRAME_M1`); the connector does not hard-code or reinterpret timeframe constants.

## Data integrity and temporal caveats

- Input datetimes must be timezone-aware; requests are normalized to UTC.
- MT5 tick millisecond timestamps and bar timestamps are converted to UTC.
- The adapter preserves the returned tick sequence. It does not silently sort, deduplicate, fill, or repair data.
- The adapter does not invent an `available_at` timestamp. MT5 historical ticks expose event timestamps, not the original receive/decision availability time needed to prove zero-latency execution. Treat historical replay as event-time research unless independent availability data exists.
- Tick records with zero/invalid bid or ask may be present. Conversion to canonical quotes rejects invalid values instead of silently dropping them.
- Broker symbols may have suffixes, different contract sizes, tick sizes, digits, volume steps, trading sessions, and execution/filling rules. Preserve the full symbol metadata and never assume EURUSD specifications apply to another symbol or broker.
- MT5 bar data is broker/terminal-history specific. Verify terminal history coverage, timezone assumptions, gaps, and spread fields before using it for training.
- Retail FX tick volume is not centralized exchange volume.

## Safety boundary

This module contains no order-submission methods. The next step is to define a broker-neutral interface and a separate demo-only execution adapter. Before any order capability is added, implement account-currency conversion, margin/leverage, financing, stop execution, gaps/slippage, stop-out, broker volume constraints, idempotent order handling, reconciliation, independent risk limits, and a fail-closed kill switch. Real-money trading remains disabled until explicit human approval and successful forward demo validation.


## Exporting MT5 historical ticks

On the connected WMMARKETS demo terminal, export an exact symbol and
timezone-aware interval without inventing quote receive time:

```powershell
python scripts/export_mt5_quotes.py --symbol "EURUSD@" --start "2024-01-01T00:00:00Z" --end "2024-02-01T00:00:00Z" --license-notes "[record the broker data-use terms reviewed]" --output-dir data/mt5/EURUSD-at-2024-01
```

The export directory contains the raw MT5 tick response, a canonical
bid/ask-only Parquet dataset, its dataset manifest, and an export manifest
with server/build/symbol metadata, hashes, query interval, and explicit counts
of rows dropped because they were not valid two-sided quotes or were crossed.
Source order and duplicate event timestamps are preserved; no availability
timestamp is fabricated. The CLI is read-only and refuses non-demo accounts,
wrong servers, or output-directory overwrites.


If MT5 returns ticks but none contain a valid two-sided non-crossed quote, the exporter still preserves the raw tick Parquet file and writes a `no_valid_quotes` export manifest. No canonical quotes dataset is created in that case.

## Standalone export when the repository is not cloned locally

A standalone MQL5 script is provided at
`mt5/Scripts/ForexAI_TickExport.mq5`. It runs inside the already-open MT5
terminal and does not require Python, Git, or a local Forex-AI checkout.

1. In MT5, choose **File → Open Data Folder**.
2. Open the `MQL5\Scripts` folder.
3. Download `ForexAI_TickExport.mq5` from the repository's `foundation`
   branch and copy it into that folder.
4. Press **F4** in MT5 to open MetaEditor. Open the copied script and press
   **F7** to compile it.
5. Return to MT5, right-click **Navigator → Scripts → Refresh**, then drag
   `ForexAI_TickExport` onto any chart.
6. In the input dialog, keep the exact symbol `EURUSD@`. Set the start and
   end dates (UTC; end is exclusive), and choose a new output filename.
   Start with a short interval, such as one month, to verify history access.
7. The CSV is written to the terminal's `MQL5\Files` folder. Send that CSV
   back here for validation and conversion into the project's canonical,
   provenance-tracked dataset.

The script only reads historical ticks. It does not submit or modify orders.
It exports time in milliseconds since Unix epoch plus bid, ask, last, volume,
real volume, and tick flags. It refuses to overwrite an existing output file.
MT5 may return only the history currently available to the terminal; a
successful script run is not proof of complete historical coverage. The
resulting CSV must be checked for date coverage, ordering, gaps, duplicate
timestamps, invalid/crossed quotes, and broker data-use restrictions before
training.


# MetaTrader 5 integration

## Raw MT5 CSV diagnostics (before conversion or training)

For a CSV produced by the standalone ForexAI_TickExport.mq5, generate a
non-destructive JSON report:

    python scripts/diagnose_mt5_ticks.py --input ForexAI_EURUSD_at_ticks.csv --output diagnostics/eurusd_ticks.json

The report includes UTC coverage, row counts, timestamp order and duplicate
millisecond counts, positive inter-tick interval percentiles and long-gap
warnings, quote validity, spread percentiles/outlier counts, and tick-flag
frequencies. The default EURUSD pip size is 0.0001; specify another
--pip-size for instruments with a different pip convention.

Diagnostics do not sort, deduplicate, repair, or remove any source records.
Repeated timestamps are possible in MT5 tick streams and are reported
separately from out-of-order pairs. Wide spreads and long gaps are warnings,
not automatic exclusions. Keep the original CSV and review the report before
converting data into a training dataset.

