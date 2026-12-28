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
