# MT5 Strategy Tester bridge — first proof of concept

## Scope and safety

This increment introduces a deterministic MQL5 Expert Advisor and Python run-artifact tooling. It is a tester-only proof of concept, not an RL policy, a profitability claim, or a live-trading integration. The EA uses a simple completed-bar direction rule, targets long/flat, and never modifies a position with a different magic number. It contains no network socket or Python callback.

## Files

- `mt5/Experts/ForexAI/ForexAI_TesterBridge.mq5`: EA source; compile in MetaEditor.
- `src/forex_ai/mt5_tester.py`: immutable run preparation, Windows terminal launch helper, strict TSV ingestion, hashes, manifest and event log.
- `scripts/prepare_mt5_tester.py`: create a unique run folder and tester.ini.
- `scripts/ingest_mt5_transitions.py`: validate and register the EA telemetry artifact.
- `tests/test_mt5_tester.py`: portable tests; no MT5 terminal required.

## Prepare a run

Install the project and dependencies, then run:

```powershell
python scripts/prepare_mt5_tester.py --run-id poc-eurusd-001 --symbol EURUSD --timeframe M1 --start 2024-01-01 --end 2024-02-01 --deposit 10000 --currency USD --leverage 1:100
```

The command creates `runs/mt5/<run-id>/` containing:
- `manifest.json`: configuration and run status;
- `events.jsonl`: append-only lifecycle events;
- `tester.ini`: MT5 command-line tester configuration;
- `expert_inputs.set`: EA inputs, including the matching run ID.

Preparation is not execution. Copy the EA source into the terminal's `MQL5/Experts/ForexAI/` directory and compile it. The EA refuses to initialize outside Strategy Tester. To launch from the CLI, supply `--launch`, `--terminal` (the terminal executable), and `--tester-profile-dir` (the terminal's `MQL5/Profiles/Tester` directory). The runner copies the run-specific `.set` file there without overwriting an existing file, launches the terminal, waits for it to exit, and records input-install, launch, exit or timeout events. Alternatively, copy `expert_inputs.set` into that profile directory as `<run-id>.set` and launch `tester.ini` manually. The set file uses native fixed-value syntax. Confirm the terminal has the intended broker/server, symbol history and real-tick coverage before running. The run manifest records the source revision and EA source hash when available. The generated tester.ini explicitly uses MT5 model 4 (every tick based on real ticks), normal execution mode, no optimization, and no cloud agents. Verify the terminal's selected settings match the manifest.

## Broker-specific first-run profile: `EURUSD@`

The initial broker symbol supplied for this setup is exactly `EURUSD@`. Preserve this spelling and suffix in the tester configuration; do not normalize it to `EURUSD` or `EURUSD@`. Before preparing or launching the pass, confirm that `EURUSD@` appears exactly in the connected broker's Market Watch and that the terminal has the intended broker/server selected.

Example preparation command (dates and account settings are illustrative and must be replaced with the approved test window and the broker/account settings you intend to reproduce):

```powershell
python scripts/prepare_mt5_tester.py --run-id eurusd-at-baseline-001 --symbol "EURUSD@" --timeframe M1 --start 2024-01-01 --end 2024-02-01 --deposit 10000 --currency USD --leverage 1:100 --lots 0.01
```

This command only prepares artifacts; it does not start MT5. The first pass should use one local tester agent, no optimization, no cloud agents, and the real-tick model when the broker has adequate real-tick history. Verify the broker's account currency, leverage, symbol contract/tick/volume specifications, commission, swap and historical coverage before interpreting results. The example's deposit, leverage, dates and lot size are not assertions about the user's account.

## Collect and ingest

The EA writes `ForexAI/<run-id>_transitions.tsv` in the tester agent's MQL5/Files directory. Tester agents may use separate data folders; locate the artifact in the agent that executed the pass. Copy it into an accessible location, then run:

```powershell
python scripts/ingest_mt5_transitions.py --run-dir runs/mt5/poc-eurusd-001 --transitions C:\\path\\to\\poc-eurusd-001_transitions.tsv
```

Ingestion rejects mismatched run IDs, wrong schema, non-sequential steps, backwards event timestamps, invalid quotes/actions, non-finite values and empty files. On success it copies the TSV into the run directory and writes `ingestion_summary.json`, updates the manifest with the artifact hash, and appends an event to `events.jsonl`.

## Transition semantics and limitations

Each row is one decision made on the first tick of a new bar. The baseline uses only the two most recently completed bar closes. The pre-action observation vector records the one-bar close return, current spread fraction, pre-action position state, and pre-action equity return relative to initial balance. `event_time_unix` is the MT5 tick event timestamp, not a quote-receive/availability timestamp. The reward is the change in account equity since the preceding logged decision, denominated in account currency. Action values are 0=hold/blocked, 1=target long, 3=target flat. Position type is -1=flat, 0=buy, 1=sell.

This initial telemetry does not yet include a complete deal ledger, partial-fill reconstruction, swap attribution or independent reward recomputation from every deal. It is enough to test the bridge, causal observation timing, artifact transport and ingestion contract. Do not use it as an RL training dataset until those accounting and integrity checks are implemented.

## First testing-stage acceptance criteria

1. EA compiles without errors in the target MetaEditor build.
2. A short single-symbol real-tick Strategy Tester pass completes without EA runtime errors.
3. Exactly one run ID appears in the output; step IDs are sequential and event times never move backwards.
4. The Python importer validates the exported file and records its SHA-256.
5. The same terminal, symbol, dates, tester model and EA inputs can reproduce the run structure; compare trade/deal output and equity path for deterministic consistency.
6. Python unit tests and repository CI pass.

The terminal configuration requires the EA compiled to `.ex5` under `MQL5/Experts/ForexAI/` and the input set file copied to `MQL5/Profiles/Tester/`. MT5 resolves `ExpertParameters` from this profile folder and writes reports under its installation directory. The actual MT5 pass requires the user's Windows MT5 terminal, broker history and local execution environment. CI can validate preparation and ingestion but cannot compile MQL5 or prove terminal execution.
